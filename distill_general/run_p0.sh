#!/usr/bin/env bash
# P0 launcher. DOES NOTHING until the teacher shards exist. The teacher step (extract_*.py) is a separate, approved action.
# Student training (3060, nice) and stage 2 are cheap: ~2 sizes x 2 archs x 4 arms.
set -euo pipefail
SH=${SHARDS:-/mnt/homelab-external/gb105_gen/shards_p0}; OUT=${OUT:-/mnt/homelab-external/gb105_gen/p0}; TOK=${TOK:-tok/tokenizer.json}
[ -d "$SH" ] || { echo "no teacher shards at $SH: run extraction first (needs Julian's go)"; exit 2; }
for size in 3e6 15e6; do for arch in nca transformer; do for mode in kd ce; do
  run="$OUT/${arch}_${size}_${mode}"; mkdir -p "$run"
  nice -n 10 python train_stage1.py --arch $arch --size $size --mode $mode --shards "$SH/train_*.npz" --val "$SH/val_*.npz" \
     --tokens 50e6 --vocab_counts "$SH/vocab_counts.npy" --out "$run"
  for bench in apibank curated; do
    ood=(); [ $bench = curated ] && ood=(--ood hermes_ood)
    arms=("$run"); [ $mode = kd ] && arms+=(scratch)       # scratch arm is mode independent, run once
    for who in "${arms[@]}"; do
      tag=$(basename "$who")
      nice -n 10 python finetune_stage2.py --run "$who" --arch $arch --size $size --bench $bench --tok "$TOK" \
         --s2t "$run/s2t.npy" "${ood[@]}" --out "$OUT/s2_${arch}_${size}_${bench}_${tag}.json"
    done
  done
done; done; done
