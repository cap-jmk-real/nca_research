import numpy as np, torch, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from models import CausalNCA, TransformerLM, build, n_params
from kd import kd_loss, map_topk
import torch.nn.functional as F

torch.manual_seed(0)
V = 500
for kind in ("nca", "transformer"):
    m = build(kind, 3e6, V).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else None
    a = torch.randint(0, V, (2, 40)); b = a.clone(); b[:, 25:] = torch.randint(0, V, (2, 15))
    with torch.no_grad():
        d = (m(a) - m(b))[:, :25].abs().max().item(), (m(a) - m(b))[:, 25:].abs().max().item()
    print(kind, n_params(m), "past-diff", d[0], "future-diff", d[1])
    assert d[0] < 1e-4 and d[1] > 1e-4, "causality violated"
# kd: with full-vocab top-k the loss equals KL
logits = torch.randn(2, 5, 17); pt = F.softmax(torch.randn(2, 5, 17), -1)
ids = torch.arange(17).expand(2, 5, 17)
ref = F.kl_div(F.log_softmax(logits, -1), pt, reduction="none").sum(-1).mean()
got = kd_loss(logits, ids, pt, torch.ones(2, 5, dtype=torch.bool))
print("kd full-support", ref.item(), got.item()); assert abs(ref.item() - got.item()) < 1e-4
# mapping merges unk mass
t2s = np.array([0, 1, 2, 2, 2, 5]); ids_t = np.array([[1, 3, 4, 5]]); lp = np.log(np.array([[.4, .2, .1, .3]], dtype=np.float32))
i2, p2 = map_topk(ids_t, lp, t2s, unk=2); print(i2, p2); assert abs(p2.sum() - 1.0) < 1e-5 and abs(p2[0, 1] - .3) < 1e-5
print("ALL OK")
