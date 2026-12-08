"""Print the student size ladder: non-embedding params, compression ratios, FLOPs per token (NCA vs Transformer)."""
import sys, json
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from models import build, n_params
TEACHER = {"total_35B": 35e9, "active_3B": 3e9, "all_incl_ngram_56.8B": 56.8e9}
V = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
rows = []
for target in (0.5e6, 3e6, 15e6, 50e6, 100e6):
    for kind in ("nca", "transformer"):
        m = build(kind, target, V)
        p = n_params(m)
        rows.append(dict(kind=kind, target=target, **p, gflops_tok=m.flops_per_token() / 1e9,
                         cr_35B=round(35e9 / p["non_embedding"]), cr_active=round(3e9 / p["non_embedding"])))
for r in rows:
    print(json.dumps(r))
