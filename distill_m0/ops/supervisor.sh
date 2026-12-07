#!/usr/bin/env bash
# Box-side supervisor for GB-105 M0. Reaches engine over the existing reverse tunnel only.
# Loop: ensure the engine user unit is running; every ~15 min pull labels/STATUS to the box, commit + push to the branch.
# Stop: touch /workspace/gb105-nca-distill/ops/SUPERVISOR_STOP
OPS=/workspace/gb105-nca-distill/ops; REPO=/workspace/gb105-nca-distill/repo; LOG=$OPS/supervisor.log
BASE=/mnt/homelab-external/gb105_m0/work
echo "$(date '+%F %T') supervisor start pid $$" >> "$LOG"
last_sync=0
while [ ! -e "$OPS/SUPERVISOR_STOP" ]; do
  out=$(timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=15 engine 'bash -s' < "$OPS/engine_ensure.sh" 2>&1 | tail -6 | tr '\n' ' ')
  echo "$(date '+%F %T') ensure: ${out:-<no output>}" >> "$LOG"
  echo "${out}" > "$OPS/last_ensure.txt"
  if echo "$out" | rg -q "STATE=(ACTIVE|STARTED|FINISHED)"; then
    now=$(date +%s)
    if [ $((now-last_sync)) -ge 900 ] || echo "$out" | rg -q "STATE=FINISHED"; then
      mkdir -p "$REPO/distill_m0/results"
      if timeout 120 scp -q "engine:$BASE/labels.jsonl" "engine:$BASE/STATUS.json" "$REPO/distill_m0/results/" 2>>"$LOG"; then
        timeout 60 scp -q "engine:$BASE/decisions.manifest.json" "engine:$BASE/m0_report.json" "engine:$BASE/m0_report.md" "$REPO/distill_m0/results/" 2>/dev/null
        cp "$REPO/distill_m0/results/labels.jsonl" "$OPS/labels.backup.jsonl"
        cd "$REPO" && git add distill_m0/results && git commit -qm "GB-105 M0: labels checkpoint $(date '+%F %T')" 2>>"$LOG" && git push -q origin gb105/m0-teacher-labels 2>>"$LOG"
        last_sync=$now; echo "$(date '+%F %T') synced $(wc -l < "$REPO/distill_m0/results/labels.jsonl") rows" >> "$LOG"
      fi
    fi
    echo "$out" | rg -q "STATE=FINISHED" && { echo "$(date '+%F %T') finished, supervisor exiting" >> "$LOG"; exit 0; }
  fi
  sleep 300
done
