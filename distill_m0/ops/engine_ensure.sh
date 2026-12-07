#!/usr/bin/env bash
# Runs ON engine (via ssh bash -s). Idempotent. Installs/starts the GB-105 M0 user unit. Never touches other units/processes.
set -u
BASE=/mnt/homelab-external/gb105_m0
BR=gb105/m0-teacher-labels
mountpoint -q /mnt/homelab-external || { echo "STATE=NOMOUNT"; exit 3; }
mkdir -p "$BASE/work"
[ -d "$BASE/repo/.git" ] || git clone -q --branch "$BR" https://github.com/cap-jmk-real/nca_research.git "$BASE/repo" || { echo "STATE=CLONEFAIL"; exit 4; }
git -C "$BASE/repo" fetch -q origin "$BR" && git -C "$BASE/repo" merge -q --ff-only "origin/$BR" || echo "WARN=ffonly-failed"
ROOT=""
for c in "$HOME/nca_data" "$HOME/nca_data_e1" /mnt/homelab-external/nca_data /mnt/homelab-external/nca_research; do
  ok=1; for b in curated bfcl_e1v2 toolbench apibank; do [ -s "$c/stage0_splits/$b/test.jsonl" ] || ok=0; done
  [ $ok = 1 ] && { ROOT="$c"; break; }
done
[ -n "$ROOT" ] || { echo "STATE=NODATAROOT"; exit 5; }
if systemctl --user is-active --quiet gb105-m0.service; then echo "STATE=ACTIVE root=$ROOT"; cat "$BASE/work/STATUS.json" 2>/dev/null; exit 0; fi
[ -e "$BASE/work/FINISHED" ] && { echo "STATE=FINISHED"; exit 0; }
curl -sf -m 10 http://10.63.81.100:8084/health >/dev/null || { echo "STATE=TEACHER_DOWN"; exit 6; }
PATH="$HOME/nca_venv/bin:$PATH" python3 -c "import numpy" 2>/dev/null || { echo "STATE=NONUMPY"; exit 7; }
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/gb105-m0.service" <<UNIT
[Unit]
Description=GB-105 M0 Qwen4 teacher labelling (resumable, single request at a time)
After=network-online.target
ConditionPathExists=!$BASE/work/FINISHED

[Service]
Type=simple
Environment=NCA_DATA_ROOT=$ROOT
Environment=M0_WORK=$BASE/work
Environment=PATH=$HOME/nca_venv/bin:/usr/local/bin:/usr/bin:/bin
ExecStartPre=/usr/bin/mountpoint -q /mnt/homelab-external
ExecStart=/bin/bash $BASE/repo/distill_m0/run_m0.sh
Nice=19
IOSchedulingClass=idle
CPUWeight=20
Restart=on-failure
RestartSec=120

[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload && systemctl --user enable --now gb105-m0.service && echo "STATE=STARTED root=$ROOT"
