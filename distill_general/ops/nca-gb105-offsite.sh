#!/bin/bash
# GB-130: offsite copy of the GB-105 teacher data persisted on engine (~/nca_data_e1/gb105_teacher, gb105_state) to the two
# encrypted Hetzner restic repos used by research-backup-now (nbg1 nca_research with Object Lock, fsn1). Incremental, run by
# nca-gb105-offsite.timer every 30 min under nice/ionice idle. Only on the root disk (sda2), never /mnt/homelab-external.
# No secrets printed (env files sourced in a subshell, set +x). Never forgets/prunes.
set -euo pipefail; set +x
mkdir -p ~/.local/state/research-backup; L=~/.local/state/research-backup/nca-gb105-offsite.log
exec 9>~/.local/state/research-backup/lock; flock -w 1200 9 || { echo "$(date -Is) lock busy, skip" >>"$L"; exit 0; }
P=(); for d in ~/nca_data_e1/gb105_teacher ~/nca_data_e1/gb105_state; do [ -e "$d" ] && P+=("$d"); done
[ ${#P[@]} -gt 0 ] || { echo "$(date -Is) nothing to back up" >>"$L"; exit 0; }
LIM=$(h=$(date +%-H); [ "$h" -ge 7 ] && [ "$h" -lt 23 ] && echo 4000 || echo 0)
rc=0
for ENV in ~/.config/nca_restic.env ~/.config/research_restic_fsn1.env; do
  ( set -a; . "$ENV"; set +a
    restic cat config >/dev/null 2>>"$L" || { echo "$(date -Is) UNREACHABLE $(basename "$ENV")" >>"$L"; exit 2; }
    if restic backup -q --skip-if-unchanged --limit-upload "$LIM" --exclude '*.part' --exclude '*.tmp*' \
         --tag research --tag nca-offsite --tag gb105 "${P[@]}" >>"$L" 2>&1; then
      id=$(restic snapshots -q --tag nca-offsite --latest 1 --json | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d[-1]["short_id"] if d else "-")')
      echo "$(date -Is) ok $(basename "$ENV") snapshot $id" >>"$L"
    else echo "$(date -Is) FAIL $(basename "$ENV")" >>"$L"; exit 1; fi
  ) || rc=$?
done
exit $rc
