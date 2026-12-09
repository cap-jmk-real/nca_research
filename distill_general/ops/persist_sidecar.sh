#!/usr/bin/env bash
# GB-130b: persist-only loop (no uploads, no pipeline start, no session stop) for a session driven by an older driver.
# Every 60 s: VM manifest -> persist_box.py pull (sha256 VM->box->engine, MANIFEST.tsv). Exits when the session is gone or
# the given driver pid exits. Usage: persist_sidecar.sh DRIVER_PID
set -uo pipefail
export R=${R:-$(cd "$(dirname "$0")/.." && pwd)}
source "$R/colab_driver.sh"
INC=$(date +%Y%m%d-%H%M%S)-sidecar
vm_py >/dev/null <<PY || true
import os; os.makedirs("$RD", exist_ok=True)
PY
timeout "$UP_TIMEOUT" $C upload -s "$S" "$R/vm_manifest.py" "$RD/vm_manifest.py" >/dev/null 2>&1
log "sidecar: persisting artifacts of session $S every 60 s while driver $1 runs (logs teacher/logs/vm$INC)"
while kill -0 "$1" 2>/dev/null && sess_alive; do persist_now; sleep 60; done
log "sidecar: exit (driver or session gone)"
