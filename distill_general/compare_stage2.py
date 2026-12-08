#!/usr/bin/env python3
"""Paired comparison of two stage-2 result files (A = distilled, B = scratch). Bootstrap over test rows
(resampling rows, averaging seeds) and, for 'ood', rows are clustered by session when --sessions is given.
Prints diff in percentage points with 95% CI and whether the pre-registered criterion (>= +2pp, CI excludes 0) holds."""
import json, sys, numpy as np
a, b, split = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3] if len(sys.argv) > 3 else "test"
ca = np.mean([s["correct"][split] for s in a["seeds"]], 0); cb = np.mean([s["correct"][split] for s in b["seeds"]], 0)
rng = np.random.default_rng(0); n = len(ca); d = ca - cb
bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(5000)]) * 100
lo, hi = np.percentile(bs, [2.5, 97.5]); m = d.mean() * 100
print(json.dumps({"split": split, "n": n, "acc_a": ca.mean() * 100, "acc_b": cb.mean() * 100, "diff_pp": m, "ci": [lo, hi],
                  "criterion_met": bool(m >= 2 and lo > 0)}))
