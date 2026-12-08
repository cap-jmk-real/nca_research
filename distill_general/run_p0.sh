#!/usr/bin/env bash
# P0 students + stage 2, on the engine 3060 (nice). Needs the downloaded teacher shards in $SH.
# Arms per (size, arch): kd (primary), ce (no teacher), kdhid (hidden-state ablation), plus scratch in stage 2.
set -euo pipefail
cd "$(dirname "$0")"
SH=${SH:-$HOME/nca_data_e1/gb105_teacher}; OUT=${OUT:-/mnt/homelab-external/gb105_gen/p0}; TOK=${TOK:-$SH/tokenizer.json}
PY=${PY:-$HOME/nca_venv/bin/python}; TOKENS=${TOKENS:-50e6}; export NCA_DATA_ROOT=${NCA_DATA_ROOT:-$HOME/nca_data} PYTHONPATH=/mnt/homelab-external/gb105_gen/pydeps
TRAIN="$SH/shards/*.npz,$SH/shards_gen/*.npz"; VAL="$SH/shards_val/*.npz,$SH/shards_genval/*.npz"
[ -d "$SH/shards" ] || { echo "no teacher shards at $SH"; exit 2; }
[ -f "$SH/vocab_counts.npy" ] || $PY - <<PY
import numpy as np, glob
c = np.zeros(248077, np.int64)
for p in glob.glob("$SH/shards/*.npz") + glob.glob("$SH/shards_gen/*.npz"):
    c += np.bincount(np.load(p)["ids"].ravel(), minlength=248077)
np.save("$SH/vocab_counts.npy", c); print("vocab counts", c.sum())
PY
for size in ${SIZES:-3e6 15e6}; do for arch in ${ARCHS:-nca transformer}; do for mode in ${MODES:-kd ce kdhid}; do
  run="$OUT/${arch}_${size}_${mode}"; mkdir -p "$run"
  extra=(); m=$mode; [ $mode = kdhid ] && { extra=(--hidden "$SH/hidden/*.npz" --beta 1.0); m=kd; }
  [ -f "$run/student.pt" ] || nice -n 10 $PY train_stage1.py --arch $arch --size $size --mode $m --shards "$TRAIN" --val "$VAL" \
     --tokens $TOKENS --vocab_counts "$SH/vocab_counts.npy" --out "$run" "${extra[@]}" > "$run/train.log" 2>&1
  [ -f "$run/general.json" ] || nice -n 10 $PY eval_items.py score-student "$run" "$SH/items" > "$run/general.json" 2>/dev/null || true
  for bench in apibank curated; do
    ood=(); [ $bench = curated ] && ood=(--ood hermes_ood)
    arms=("$run"); [ $mode = kd ] && arms+=(scratch)
    for who in "${arms[@]}"; do
      tag=$(basename "$who"); o="$OUT/s2_${arch}_${size}_${bench}_${tag}.json"
      [ -f "$o" ] || nice -n 10 $PY finetune_stage2.py --run "$who" --arch $arch --size $size --bench $bench --tok "$TOK" \
         --s2t "$run/s2t.npy" "${ood[@]}" --out "$o" > "$o.log" 2>&1
    done
  done
done; done; done
echo P0 DONE
