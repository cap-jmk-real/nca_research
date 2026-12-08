#!/usr/bin/env bash
# Box-side driver for the P0 teacher run on Julian's prepaid Colab A100 (reuses the echem worker's method: Google's
# `colab` CLI with ADC auth, isolated session state). Never touches the echem session: it waits while an echem run.sh is
# active, allocates its own session "gb105", never stops anything but "gb105". Downloads finished shards every few
# minutes to the box, mirrors them to the engine's external disk and triggers the engine's restic backup (offsite).
set -uo pipefail
N=/var/tmp/nca; R=$N/repo/distill_general; C="/var/tmp/echem-colab/venv/bin/colab --config $N/colab_sessions.json --auth=adc"
S=gb105; LOCAL=$N/teacher; ENG=/home/s4il0r/nca_data_e1/gb105_teacher; mkdir -p $LOCAL
log(){ echo "[$(date +%F' '%T)] $*"; }
echem_active(){ pgrep -f "echem-colab/venv/bin/colab .*echem-" >/dev/null || pgrep -f "li-echem-aimd/colab/headless/run.sh" >/dev/null; }
sess_alive(){ $C status -s $S 2>&1 | grep -qiE "idle|busy"; }
# 1. queue behind echem
quiet=0
while ! sess_alive; do
  if echem_active; then quiet=0; log "echem worker active, waiting"; sleep 300; continue; fi
  quiet=$((quiet+1)); [ $quiet -lt 2 ] && { sleep 300; continue; }
  if $C new -s $S --gpu A100 2>&1 | tee -a $N/colab_new.log | grep -q READY; then log "allocated A100 session $S"; break; fi
  log "A100 allocation failed (capacity), retry in 5 min"; sleep 300
done
$C usage 2>&1 | tail -3 | sed 's/^/[usage at start] /'
# 2. upload code + data (idempotent)
# Upload with verification. Big files (> 32 MB) get HTTP 500 from the runtime contents API when sent whole
# (seen 2026-12-08 for seqs_train.npy, 144 MB), so they go in 24 MB parts that the VM concatenates and checks by sha256.
vm_sha(){ $C exec -s $S --timeout 0 <<PY 2>/dev/null | grep -oE "SHA256=[0-9a-f]{64}" | tail -1 | cut -d= -f2
import hashlib, os
p = "$1"
print("SHA256=" + (hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "missing"))
PY
}
up(){
  local src=$1 dst="/content/gb105/$(basename "$2")" want got i
  want=$(sha256sum "$src" | cut -d" " -f1)
  [ "$(vm_sha "$dst")" = "$want" ] && return 0
  if [ "$(stat -c %s "$src")" -le 33554432 ]; then
    for i in 1 2 3; do $C upload -s $S "$src" "$dst" >/dev/null 2>&1; [ "$(vm_sha "$dst")" = "$want" ] && return 0; sleep 10; done
  fi
  # each source file gets its own parts dir on the VM, so parts of different files never mix on reassembly
  local pd tag rdir; tag=$(basename "$src"); rdir="/content/gb105/parts/$tag"
  pd=$(mktemp -d /var/tmp/nca/up_parts.XXXX)
  split -b 24M -d -a 2 "$src" "$pd/part_"
  $C exec -s $S <<<"import os;os.makedirs('$rdir',exist_ok=True)" >/dev/null 2>&1
  local nparts; nparts=$(ls "$pd" | wc -l)
  for p in "$pd"/part_*; do
    local pn; pn=$(basename "$p"); local pw; pw=$(sha256sum "$p" | cut -d" " -f1); local ok=0
    [ "$(vm_sha "$rdir/$pn")" = "$pw" ] && { ok=1; continue; }   # already there (resume)
    for i in 1 2 3 4; do
      $C upload -s $S "$p" "$rdir/$pn" >/dev/null 2>&1
      [ "$(vm_sha "$rdir/$pn")" = "$pw" ] && { ok=1; break; }; sleep 10
    done
    [ $ok = 1 ] || { log "upload failed (part $pn) $src"; rm -rf "$pd"; return 1; }
  done
  $C exec -s $S --timeout 0 <<PY >/dev/null 2>&1
import os
d = "$rdir"
parts = sorted(os.path.join(d, x) for x in os.listdir(d) if x.startswith("part_"))
assert len(parts) == $nparts, (len(parts), $nparts)
with open("$dst" + ".tmp", "wb") as o:
    for p in parts: o.write(open(p, "rb").read())
os.replace("$dst" + ".tmp", "$dst")
PY
  rm -rf "$pd"
  if [ "$(vm_sha "$dst")" = "$want" ]; then log "uploaded (chunked, sha256 ok) $src"; return 0; fi
  log "upload failed (checksum mismatch) $src"; return 1
}
# always run the (idempotent, sha256-verified) uploads: checking only that seqs_train.npy exists skipped the other files
upfail=0
  $C exec -s $S <<<"import os;os.makedirs('/content/gb105/parts',exist_ok=True)" >/dev/null
for f in colab_teacher.py pack_corpus.py vm_pipeline.sh; do up $R/$f $f || upfail=1; done
  up $N/tok/Qwen4.json tokenizer.json || upfail=1; up $N/items/items.jsonl items.jsonl || upfail=1
  for f in seqs_train.npy seqs_val.npy prompts_ids.jsonl; do up $N/corpus/$f $f || upfail=1; done
# verify every input on the VM by sha256 before starting anything (never start on a half-uploaded VM)
verify_inputs(){
  local bad=0 pair
  for pair in "$R/colab_teacher.py colab_teacher.py" "$R/pack_corpus.py pack_corpus.py" "$R/vm_pipeline.sh vm_pipeline.sh" \
            "$N/tok/Qwen4.json tokenizer.json" "$N/items/items.jsonl items.jsonl" "$N/corpus/seqs_train.npy seqs_train.npy" \
            "$N/corpus/seqs_val.npy seqs_val.npy" "$N/corpus/prompts_ids.jsonl prompts_ids.jsonl"; do
    local src dst; read -r src dst <<<"$pair"; [ "$(vm_sha /content/gb105/$dst)" = "$(sha256sum "$src" | cut -d" " -f1)" ] || { log "VM copy of $dst missing or wrong"; bad=1; }
  done
  return $bad
}
verify_inputs || upfail=1
for d in val train gen genval; do ls $LOCAL/shards_$d 2>/dev/null | grep npz > $N/done_$d.txt || true; up $N/done_$d.txt done_$d.txt; done
# 3. start the pipeline in the background on the VM (if not already running); also retried from the poll loop
start_pipeline(){
$C exec -s $S <<PY
import subprocess, os
# match the script's interpreter line only; plain "pgrep -f vm_pipeline.sh" also matches this exec's own payload
running = "\n".join(l for l in subprocess.run("ps -eo pid,args", shell=True, capture_output=True, text=True).stdout.splitlines()
                    if "bash vm_pipeline.sh" in l and "ps -eo" not in l)
if not running:
    env = dict(os.environ, BENCH_MIN="${BENCH_MIN:-10}", STOP_AFTER_BENCH="${STOP_AFTER_BENCH:-0}")
    subprocess.Popen("cd /content/gb105 && nohup bash vm_pipeline.sh >> pipeline.log 2>&1 &", shell=True, env=env, start_new_session=True)
    print("started")
else:
    print("already running")
PY
}
if [ $upfail = 0 ]; then
  start_pipeline
else
  log "skipping pipeline start (inputs not verified)"
fi
# 4. poll: download finished shards, mirror, back up
while sess_alive; do
  sleep 240
  # self-heal: if the VM pipeline is not running (e.g. it never started), re-verify inputs and start it (start_pipeline is a no-op if it runs)
  if ! grep -q "ALL DONE\|stop after bench" $LOCAL/pipeline.log 2>/dev/null; then
    if verify_inputs; then
      r=$(start_pipeline 2>&1 | grep -xE "started|already running" | tail -1)
      [ "$r" = started ] && log "poll: pipeline was not running, started it"
    fi
  fi
  st=$($C exec -s $S <<<"import glob,os,json;print(json.dumps({d:sorted(os.path.basename(x) for x in glob.glob(f'/content/gb105/{d}/*.npz') if '.tmp' not in x) for d in ['shards_val','shards','shards_gen','shards_genval','hidden']}));print(open('/content/gb105/pipeline.log').read()[-600:])" 2>&1)
  echo "$st" | tail -6 > $N/vm_status.txt
  js=$(echo "$st" | grep -m1 '^{')
  for d in shards_val shards shards_gen shards_genval hidden; do
    mkdir -p $LOCAL/$d
    for f in $(echo "$js" | python3 -c "import sys,json;print(' '.join(json.load(sys.stdin).get('$d',[])))" 2>/dev/null); do
      [ -f $LOCAL/$d/$f ] && continue
      $C download -s $S /content/gb105/$d/$f $LOCAL/$d/$f.part >/dev/null 2>&1 && mv $LOCAL/$d/$f.part $LOCAL/$d/$f && log "got $d/$f"
    done
  done
  for f in bench_fp8.jsonl bench_w4a16.jsonl probe.json pipeline.log items_out/items_scores.jsonl gen_done; do
    $C download -s $S /content/gb105/$f $LOCAL/$(basename $f) >/dev/null 2>&1 || true; done
  if [ -d /var/tmp/nca/teacher/shards ]; then
    ssh engine "mkdir -p $ENG" && rsync -a --partial $LOCAL/ engine:$ENG/ 2>/dev/null && ssh engine 'nice -n 10 ionice -c3 ~/bin/research-backup-now >/dev/null 2>&1 &' 2>/dev/null || log "mirror to engine failed (will retry)"
  fi
  if grep -q "ALL DONE\|stop after bench" $LOCAL/pipeline.log 2>/dev/null; then
    log "pipeline finished, final download pass done, stopping session $S"; $C usage 2>&1 | tail -3 | sed 's/^/[usage at end] /'; $C stop -s $S; break
  fi
done
log "driver exit"
