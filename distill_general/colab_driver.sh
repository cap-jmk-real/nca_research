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
up(){ $C upload -s $S "$1" "/content/gb105/$(basename "$2")" >/dev/null 2>&1 || log "upload failed $1"; }
if ! $C exec -s $S <<<"import os;print(os.path.exists('/content/gb105/seqs_train.npy'))" 2>&1 | grep -q True; then
  $C exec -s $S <<<"import os;os.makedirs('/content/gb105',exist_ok=True)" >/dev/null
  for f in colab_teacher.py pack_corpus.py vm_pipeline.sh; do up $R/$f $f; done
  up $N/tok/Qwen4.json tokenizer.json; up $N/items/items.jsonl items.jsonl
  for f in seqs_train.npy seqs_val.npy prompts_ids.jsonl; do up $N/corpus/$f $f; done
fi
for d in val train gen genval; do ls $LOCAL/shards_$d 2>/dev/null | grep npz > $N/done_$d.txt || true; up $N/done_$d.txt done_$d.txt; done
# 3. start the pipeline in the background on the VM (if not already running)
$C exec -s $S <<PY
import subprocess, os
running = subprocess.run("pgrep -f vm_pipeline.sh", shell=True, capture_output=True).stdout.strip()
if not running:
    env = dict(os.environ, BENCH_MIN="${BENCH_MIN:-10}", STOP_AFTER_BENCH="${STOP_AFTER_BENCH:-0}")
    subprocess.Popen("cd /content/gb105 && nohup bash vm_pipeline.sh >> pipeline.log 2>&1 &", shell=True, env=env, start_new_session=True)
    print("started")
else:
    print("already running")
PY
# 4. poll: download finished shards, mirror, back up
while sess_alive; do
  sleep 240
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
