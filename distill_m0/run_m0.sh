#!/usr/bin/env bash
# GB-105 M0 runner. Resumable; safe to start twice (the labeller skips finished work).
# Usage: NCA_DATA_ROOT=<data root> distill_m0/run_m0.sh
# Runs ONE request at a time against the teacher (single slot, not ours). Stop gracefully: touch $WORK/STOP.
set -euo pipefail
: "${NCA_DATA_ROOT:?set NCA_DATA_ROOT (must exist; no fallback)}"
[ -d "$NCA_DATA_ROOT" ] || { echo "NCA_DATA_ROOT missing: $NCA_DATA_ROOT" >&2; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${M0_WORK:-$NCA_DATA_ROOT/gb105_m0}"
mkdir -p "$WORK"
[ -f "$WORK/decisions.jsonl" ] || python3 "$HERE/select_decisions.py" "$WORK" "${M0_N_PER_BENCH:-500}"
rm -f "$WORK/STOP"
python3 "$HERE/label_m0.py" "$WORK"
[ "$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['state'])" "$WORK/STATUS.json")" = finished ] || { echo "labeller stopped before finishing"; exit 0; }
python3 "$HERE/analyze_m0.py" "$WORK" | tee "$WORK/m0_report.md"
touch "$WORK/FINISHED"
