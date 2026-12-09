#!/usr/bin/env bash
# Box-side driver for the P0 teacher run on Julian's prepaid Colab A100 (Google's `colab` CLI, ADC auth, isolated session state).
# Never touches the echem session: waits while an echem run.sh is active, allocates its own session (default "gb105"),
# never stops anything but its own session. ALWAYS RUN A FROZEN COPY (cp colab_driver.sh colab_driver.running-<sha>.sh), never edit a running script.
#
# v2 (GB-130): handles empty files, nullglob for part lists, distinct vm_sha results (hex | missing | error),
# every VM call goes through `colab exec -f` with timeouts, a lost session (Colab prunes runtimes) is detected and the driver
# reallocates, re-uploads only what is not verified yet and keeps an already running pipeline.
# v3 (GB-130b, 2026-12-09): every finished VM artifact (shard, gen chunk, items scores, stage marker, bench) is persisted right
# after the VM writes it (poll every 60 s: VM manifest with sha256 -> download .part -> sha256 -> rename -> rsync to engine ->
# sha256 on engine -> append teacher/MANIFEST.tsv). Logs are copied per VM incarnation (teacher/logs/vm<ts>/). On a new VM the
# driver resumes from the manifest: done lists (train shards live in teacher/shards), stage markers for complete stages
# (bench/val/train/items/gen/packgen/genscore/hidden; install + fetch always rerun) and restore of gen chunks. The reload budget
# resets whenever new work was persisted. Offsite: engine timer nca-gb105-offsite.timer (restic, see ops/).
# Test mode (cheap, no A100): SESSION=gb130t ACCEL=cpu TEST_UPLOAD_ONLY=1 ./colab_driver.sh   (DRY_RESUME=1: also run the resume step)
set -uo pipefail
N=${NCA_DIR:-/var/tmp/nca}; R=${R:-$N/repo/distill_general}   # run with R=<frozen git-archive dir> so helpers are frozen too
C="/var/tmp/echem-colab/venv/bin/colab --config $N/colab_sessions.json --auth=adc"   # absolute --config only
S=${SESSION:-gb105}; ACCEL=${ACCEL:-A100}; RD=/content/gb105; LOCAL=$N/teacher; ENG=${ENG:-/home/s4il0r/nca_data_e1/gb105_teacher}
TEST_UPLOAD_ONLY=${TEST_UPLOAD_ONLY:-0}; MAX_ALLOC=${MAX_ALLOC:-0}; MAX_RELOADS=${MAX_RELOADS:-12}; PY=${PY:-$N/venv/bin/python}; RELOADS=0
VM_TIMEOUT=${VM_TIMEOUT:-240}; VM_IDLE=${VM_IDLE:-180}; UP_TIMEOUT=${UP_TIMEOUT:-420}
PARTS_CACHE=$N/up_parts_cache; mkdir -p "$LOCAL" "$PARTS_CACHE"
log(){ echo "[$(date +%F' '%T)] $*"; }
echem_active(){ pgrep -f "echem-colab/venv/bin/colab .*echem-" >/dev/null || pgrep -f "li-echem-aimd/colab/headless/run.sh" >/dev/null; }
sess_alive(){   # retried: a single failed/slow status call must not count as a lost session
  local i; for i in 1 2 3; do timeout 90 $C status -s "$S" 2>&1 | grep -qiE "idle|busy" && return 0; [ $i = 3 ] || sleep 6; done; return 1
}

# run python from stdin on the VM via `exec -f` (never a stdin heredoc into exec), bounded by timeouts
vm_py(){   # retried (3x) on non-zero exit: single exec calls flake sporadically (kernel startup timeouts); all callers are idempotent
  local f rc=1 i; f=$(mktemp --suffix=.py "$N/vmpy.XXXXXX"); cat >"$f"
  for i in 1 2 3; do
    timeout "$VM_TIMEOUT" $C exec -s "$S" --timeout "$VM_IDLE" -f "$f" 2>/dev/null; rc=$?
    [ $rc = 0 ] && break; sleep 4
  done
  rm -f "$f"; return $rc
}
# prints: <64 hex> | missing | error   (error = could not ask the VM: session lost, timeout, ...)
vm_sha(){
  local out r i
  for i in 1 2 3; do
    out=$(vm_py <<PY
import hashlib, os
p = "$1"
print("SHA256=" + (hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else "missing"))
PY
    ) && r=$(echo "$out" | grep -oE "SHA256=([0-9a-f]{64}|missing)" | tail -1 | cut -d= -f2)
    [ -n "${r:-}" ] && { echo "$r"; return; }
    sleep 3
  done
  echo error
}
inputs(){ cat <<LIST
$R/colab_teacher.py colab_teacher.py
$R/pack_corpus.py pack_corpus.py
$R/vm_pipeline.sh vm_pipeline.sh
$N/tok/Qwen4.json tokenizer.json
$N/items/items.jsonl items.jsonl
$N/corpus/seqs_val.npy seqs_val.npy
$N/corpus/prompts_ids.jsonl prompts_ids.jsonl
$N/corpus/seqs_train.npy seqs_train.npy
$R/vm_manifest.py vm_manifest.py
LIST
}
# done lists come from the persisted manifest (train shards are in teacher/shards, not teacher/shards_train)
persist(){ NCA_DIR=$N ENG=$ENG COLAB="$C" SESSION=$S "$PY" "$R/persist_box.py" "$@"; }
refresh_done_lists(){ persist donelists | sed "s/^/[$(date +%T)] /"; }
# resume on a (new) VM: create markers for stages whose outputs are complete, restore persisted gen chunks. 0 ok | 1 | 99 lost
resume_vm(){
  local plan marks="" n=0 src rel r paths=() want
  plan=$(persist resume) || { log "resume plan failed"; return 1; }
  echo "$plan" | grep '^COUNTS' | sed "s/^/[$(date +%T)] resume /"
  marks=$(echo "$plan" | awk '$1=="MARKER"{printf "%s ", $2}')
  vm_py <<PY >/dev/null || { sess_alive || return 99; return 1; }
import os
for m in "$marks".split():
    open(os.path.join("$RD", "stage_%s.done" % m), "a").close()
os.makedirs("$RD/gen", exist_ok=True)
PY
  while read -r _ src rel; do
    want=$(sha256sum "$src" | cut -d" " -f1)
    if [ "$(stat -c %s "$src")" -le 33554432 ]; then timeout "$UP_TIMEOUT" $C upload -s "$S" "$src" "$RD/$rel" >/dev/null 2>&1 || { sess_alive || return 99; }
    else upload_big "$src" "$RD/$rel" "$want"; r=$?; [ $r = 99 ] && return 99; fi
    paths+=("$RD/$rel"); n=$((n+1))
  done < <(echo "$plan" | grep '^RESTORE')
  for m in $marks; do paths+=("$RD/stage_$m.done"); done
  if [ ${#paths[@]} -gt 0 ]; then vm_batch "${paths[@]}" || { sess_alive || return 99; return 1; }
    for r in "${paths[@]}"; do [ "${VM[$r]:-missing}" = missing ] && { log "resume: $r not on VM"; return 1; }; done; fi
  log "resume: skip stages [${marks% }], restored $n files"
  return 0
}
declare -A VM
# one exec: fills VM[path] with sha256|missing for all given VM paths. 0 ok | 1 exec failed (lost session or flake)
vm_batch(){
  local out lst tag sha path
  lst=$(printf '"%s",' "$@")
  out=$(vm_py <<PY
import hashlib, os
for p in [$lst]:
    if os.path.isfile(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
        print("SHA256 %s %s" % (h.hexdigest(), p))
    else:
        print("SHA256 missing %s" % p)
print("BATCH_END")
PY
  ) || return 1
  echo "$out" | grep -q '^BATCH_END' || return 1
  while read -r tag sha path; do [ "$tag" = SHA256 ] && VM["$path"]=$sha; done <<<"$out"
  return 0
}
# big file: 24 MB parts (cached locally per file+hash), upload only parts not already verified on the VM, then ONE exec that
# checks every part, assembles and verifies the whole file. 0 attempted | 1 failed | 99 session lost
upload_big(){
  local src=$1 dst=$2 want=$3 tag pd rdir p pn pw i exp="" out
  tag=$(basename "$src"); rdir="$RD/parts/$tag"; pd="$PARTS_CACHE/$tag-${want:0:12}"
  if [ ! -f "$pd/.complete" ]; then mkdir -p "$pd"; split -b 24M -d -a 2 "$src" "$pd/part_" && : > "$pd/.complete"; fi
  shopt -s nullglob; local parts=("$pd"/part_*); shopt -u nullglob
  [ ${#parts[@]} -gt 0 ] || { log "upload failed (no parts produced) $src"; return 1; }
  vm_py <<<"import os;os.makedirs('$rdir',exist_ok=True)" >/dev/null || { sess_alive || return 99; return 1; }
  local pl=(); for p in "${parts[@]}"; do pl+=("$rdir/$(basename "$p")"); done
  vm_batch "${pl[@]}" || { sess_alive || return 99; return 1; }
  for p in "${parts[@]}"; do
    pn=$(basename "$p"); pw=$(sha256sum "$p" | cut -d" " -f1); exp+="(\"$pn\",\"$pw\"),"
    [ "${VM[$rdir/$pn]:-}" = "$pw" ] && continue            # verified on this VM already (resume)
    timeout "$UP_TIMEOUT" $C upload -s "$S" "$p" "$rdir/$pn" >/dev/null 2>&1 || { sess_alive || return 99; }
  done
  out=$(vm_py <<PY
import hashlib, os
d = "$rdir"; exp = [$exp]; bad = []; h = hashlib.sha256()
for n, sh in exp:
    p = os.path.join(d, n)
    if not os.path.isfile(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != sh: bad.append(n)
if bad:
    print("BAD " + " ".join(bad))
else:
    with open("$dst" + ".tmp", "wb") as o:
        for n, sh in exp:
            b = open(os.path.join(d, n), "rb").read(); h.update(b); o.write(b)
    if h.hexdigest() == "$want":
        os.replace("$dst" + ".tmp", "$dst"); print("ASSEMBLED " + h.hexdigest())
    else:
        print("FINAL_MISMATCH " + h.hexdigest())
PY
  ) || { sess_alive || return 99; return 1; }
  echo "$out" | grep -E "^(ASSEMBLED|BAD|FINAL_MISMATCH)" | sed "s|^|[$(date +%T)] $tag: |"
  return 0
}
# upload every input + done lists, verified by sha256 on the VM in batches. 0 all verified | 1 failed | 99 session lost
upload_all(){
  local round src dst r d paths pending p want
  declare -A WANT SRC; local order=()
  vm_py <<<"import os;os.makedirs('$RD/parts',exist_ok=True)" >/dev/null || { sess_alive || return 99; return 1; }
  refresh_done_lists
  while read -r src dst; do
    [ -f "$src" ] || { log "upload failed (local source missing) $src"; return 1; }
    WANT[$dst]=$(sha256sum "$src" | cut -d" " -f1); SRC[$dst]=$src; order+=("$dst")
  done < <(inputs; for d in val train gen genval; do echo "$N/done_$d.txt done_$d.txt"; done)
  for round in 1 2 3 4; do
    paths=(); for dst in "${order[@]}"; do paths+=("$RD/$dst"); done
    vm_batch "${paths[@]}" || { sess_alive || return 99; sleep 10; continue; }
    pending=(); for dst in "${order[@]}"; do [ "${VM[$RD/$dst]:-}" = "${WANT[$dst]}" ] || pending+=("$dst"); done
    [ ${#pending[@]} = 0 ] && { log "all ${#order[@]} files verified by sha256 on the VM (round $round)"; return 0; }
    log "round $round: ${#pending[@]} to (re)upload: ${pending[*]}"
    for dst in "${pending[@]}"; do
      src=${SRC[$dst]}; want=${WANT[$dst]}
      if [ ! -s "$src" ]; then vm_py <<<"open('$RD/$dst','wb').close()" >/dev/null || { sess_alive || return 99; }
      elif [ "$(stat -c %s "$src")" -le 33554432 ]; then timeout "$UP_TIMEOUT" $C upload -s "$S" "$src" "$RD/$dst" >/dev/null 2>&1 || { sess_alive || return 99; }
      else upload_big "$src" "$RD/$dst" "$want"; r=$?; [ $r = 99 ] && return 99
      fi
    done
  done
  log "upload failed after 4 rounds, unverified: ${pending[*]}"; return 1
}
# verify only (inputs, not done lists): 0 ok | 1 bad | 99 lost
verify_inputs(){
  local bad=0 src dst paths=() ; declare -A W
  while read -r src dst; do W[$dst]=$(sha256sum "$src" | cut -d" " -f1); paths+=("$RD/$dst"); done < <(inputs)
  vm_batch "${paths[@]}" || { sess_alive || return 99; return 1; }
  for dst in "${!W[@]}"; do [ "${VM[$RD/$dst]:-}" = "${W[$dst]}" ] || { bad=1; log "VM copy of $dst ${VM[$RD/$dst]:-?} (wrong or missing)"; }; done
  return $bad
}
start_pipeline(){   # prints started | already running ; keeps a running pipeline untouched
  vm_py <<PY
import subprocess, os
running = "\n".join(l for l in subprocess.run("ps -eo pid,args", shell=True, capture_output=True, text=True).stdout.splitlines()
                    if "bash vm_pipeline.sh" in l and "ps -eo" not in l)
if not running:
    env = dict(os.environ, BENCH_MIN="${BENCH_MIN:-10}", STOP_AFTER_BENCH="${STOP_AFTER_BENCH:-0}")
    subprocess.Popen("cd $RD && nohup bash vm_pipeline.sh >> pipeline.log 2>&1 &", shell=True, env=env, start_new_session=True)
    print("started")
else:
    print("already running")
PY
}
ensure_session(){
  local quiet=0 tries=0 gpu=""
  case "$ACCEL" in cpu|CPU|"") gpu="";; *) gpu="--gpu $ACCEL";; esac
  while ! sess_alive; do
    if [ "$ACCEL" = A100 ] && echem_active; then quiet=0; log "echem worker active, waiting"; sleep 300; continue; fi
    if [ "$ACCEL" = A100 ]; then quiet=$((quiet+1)); [ $quiet -lt 2 ] && { sleep 300; continue; }; fi
    tries=$((tries+1)); [ "$MAX_ALLOC" -gt 0 ] && [ $tries -gt "$MAX_ALLOC" ] && { log "giving up allocating $S after $MAX_ALLOC tries"; return 1; }
    if timeout 900 $C new -s "$S" $gpu 2>&1 | tee -a "$N/colab_new.log" | grep -q READY; then log "allocated $ACCEL session $S"; return 0; fi
    log "$ACCEL allocation failed (capacity), retry in 5 min"; sleep 300
  done
  return 0
}
poll_loop(){   # 0 finished | 1 session lost
  local k=0 out
  while sess_alive; do
    sleep "${POLL_SLEEP:-60}"; k=$((k+1))
    sess_alive || { persist_now; return 1; }
    if [ $((k % 5)) = 0 ] && ! grep -q "ALL DONE\|stop after bench" "$LOCAL/pipeline.log" 2>/dev/null; then
      verify_inputs; r=$?; [ $r = 99 ] && return 1
      if [ $r = 0 ]; then r=$(start_pipeline 2>&1 | grep -xE "started|already running" | tail -1); [ "$r" = started ] && log "poll: pipeline was not running, started it"; fi
    fi
    persist_now
    tail -6 "$LOCAL/pipeline.log" 2>/dev/null > "$N/vm_status.txt"
    if grep -q "ALL DONE\|stop after bench" "$LOCAL/pipeline.log" 2>/dev/null; then
      persist_now
      log "pipeline finished, final persist pass done, stopping session $S"; $C usage 2>&1 | tail -3 | sed 's/^/[usage at end] /'; $C stop -s "$S"; return 0
    fi
  done
  persist_now; return 1
}
# one persist pass: VM manifest -> download new artifacts (sha256) -> engine (sha256) -> MANIFEST.tsv. Resets the reload budget
persist_now(){
  local out n
  cat "$R/vm_manifest.py" | vm_py > "$N/vm_manifest.jsonl.tmp" 2>/dev/null && mv "$N/vm_manifest.jsonl.tmp" "$N/vm_manifest.jsonl" || return 1
  out=$(persist pull "$N/vm_manifest.jsonl" "$INC" 2>&1); echo "$out" | grep -v '^PERSISTED'
  n=$(echo "$out" | awk '/^PERSISTED/{print $2}')
  [ "${n:-0}" -gt 0 ] && { [ $RELOADS -gt 0 ] && log "new work persisted, reload budget reset ($RELOADS -> 0)"; RELOADS=0; }
  return 0
}
main(){
  local r
  persist bootstrap
  while true; do
    ensure_session || exit 2
    INC=$(date +%Y%m%d-%H%M%S); log "VM incarnation $INC (logs: teacher/logs/vm$INC)"
    $C usage 2>&1 | tail -3 | sed 's/^/[usage at start] /'
    upload_all; r=$?
    if [ $r = 99 ]; then RELOADS=$((RELOADS+1)); log "session lost during upload (reload $RELOADS/$MAX_RELOADS), reallocating"; [ $RELOADS -gt "$MAX_RELOADS" ] && { log "too many reloads, exit"; exit 3; }; continue; fi
    if [ $r != 0 ]; then
      log "inputs not verified, not starting the pipeline"
      [ "$TEST_UPLOAD_ONLY" = 1 ] && exit 1
      RELOADS=$((RELOADS+1)); [ $RELOADS -gt "$MAX_RELOADS" ] && { log "too many failed upload rounds, exit"; exit 3; }; sleep 120; continue
    fi
    log "all inputs verified by sha256 on the VM"
    if [ "$TEST_UPLOAD_ONLY" = 1 ]; then
      log "TEST_UPLOAD_ONLY: listing and hashing on the VM"
      vm_py <<PY
import hashlib, os
d = "$RD"
for x in sorted(os.listdir(d)):
    p = os.path.join(d, x)
    if os.path.isfile(p): print("VM %10d %s %s" % (os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest(), x))
PY
      while read -r src dst; do echo "LOCAL $(stat -c %s "$src") $(sha256sum "$src" | cut -d" " -f1) $dst"; done < <(inputs; for d in val train gen genval; do echo "$N/done_$d.txt done_$d.txt"; done)
      [ "${STOP_TEST_SESSION:-1}" = 1 ] && $C stop -s "$S"
      exit 0
    fi
    resume_vm; r=$?
    if [ $r = 99 ]; then RELOADS=$((RELOADS+1)); log "session lost during resume (reload $RELOADS/$MAX_RELOADS), reallocating"; [ $RELOADS -gt "$MAX_RELOADS" ] && { log "too many reloads, exit"; exit 3; }; continue; fi
    [ $r != 0 ] && { log "resume step failed, not starting the pipeline"; sleep 120; continue; }
    [ "${DRY_RESUME:-0}" = 1 ] && { vm_py <<<"import glob;print('VM markers:', sorted(glob.glob('$RD/stage_*.done')))"; persist_now; [ "${STOP_TEST_SESSION:-1}" = 1 ] && $C stop -s "$S"; exit 0; }
    r=$(start_pipeline 2>&1 | tail -1); log "pipeline: $r"
    poll_loop && break
    RELOADS=$((RELOADS+1)); log "session lost while polling (reload $RELOADS/$MAX_RELOADS), reallocating and resuming"
    [ $RELOADS -gt "$MAX_RELOADS" ] && { log "too many reloads, exit"; exit 3; }
  done
  log "driver exit"
}
[[ "${BASH_SOURCE[0]}" == "$0" ]] && main "$@"
