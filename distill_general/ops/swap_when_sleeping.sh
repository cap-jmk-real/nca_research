#!/usr/bin/env bash
# GB-130b: replace the running driver by a new frozen copy only while the old one sleeps between capacity retries
# (its only child is `sleep`, i.e. no session call in flight and no session being worked), or after it exited by itself.
# Usage: swap_when_sleeping.sh OLD_PID FROZEN_DIR NEW_LOG
set -uo pipefail
OLD=$1; F=$2; NEWLOG=$3; N=/var/tmp/nca; C="/var/tmp/echem-colab/venv/bin/colab --config $N/colab_sessions.json --auth=adc"
log(){ echo "[$(date +%F' '%T)] swap: $*"; }
log "waiting for driver $OLD to be in a capacity-retry sleep"
while kill -0 "$OLD" 2>/dev/null; do
  kids=$(pgrep -P "$OLD" -a | awk '{print $2}' | sort -u | tr '\n' ' ')
  last=$(tail -1 $N/driver_gb130.log)
  if [ "$kids" = "sleep " ] && echo "$last" | grep -qE "allocation failed \(capacity\), retry in 5 min|echem worker active, waiting" \
     && ! timeout 90 $C status -s gb105 2>&1 | grep -qiE "idle|busy"; then
    log "old driver $OLD sleeps (last: $last), no live gb105 session: stopping it"
    kill -TERM "$OLD"; pkill -TERM -P "$OLD" sleep; sleep 3; kill -0 "$OLD" 2>/dev/null && { log "old driver still alive, retry later"; sleep 20; continue; }
    break
  fi
  sleep 20
done
kill -0 "$OLD" 2>/dev/null && exit 1
log "old driver $OLD gone, starting $F/colab_driver.sh (log $NEWLOG, reload budget starts at 0/12)"
cd $N && R=$F nohup "$F/colab_driver.sh" >> "$NEWLOG" 2>&1 &
log "new driver pid $!"
