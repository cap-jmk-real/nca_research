#!/usr/bin/env python3
"""Stage 2: fine-tune a student (distilled / CE-pretrained / from scratch) on gold tool-decision data and evaluate.

  finetune_stage2.py --run RUN_DIR|scratch --arch nca --size 3e6 --bench apibank|curated --tok tokenizer.json
                     --s2t RUN_DIR/s2t.npy --seed 0 --out OUT.json [--ood hermes_ood]

Text = prompt serialisation of (goal, recent steps), last 384 tokens; features = last-position final hidden;
head = Linear(h, 13). Whole network is fine-tuned. LR picked per arm on val from {3e-4,1e-3,3e-3}, 3 seeds.
`--run scratch` uses random init of the same architecture. Writes per-row correctness for paired bootstrap.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage0")); sys.path.insert(0, str(Path(__file__).parent))
from common import load_split  # noqa: E402
from models import build  # noqa: E402
LABELS = json.load(open(ROOT / "stage0" / "labels.json")); L2I = {l: i for i, l in enumerate(LABELS)}


def serialise(e) -> str:
    hist = "\n".join(f"- {t}: {str(r)[:300]}" for t, r in list(e.steps)[-6:]) or "(none yet)"
    return f"User goal:\n{e.goal[:500]}\n\nRecent steps:\n{hist}\n\nNext tool:"


def encode(exs, tok, t2s, maxlen=192):
    out = []
    for e in exs:
        ids = t2s[np.array(tok.encode(serialise(e)).ids[-maxlen:])]
        out.append(ids)
    return out


def pad(batch, dev):
    T = max(len(x) for x in batch); x = np.zeros((len(batch), T), np.int64)
    for i, b in enumerate(batch):
        x[i, T - len(b):] = b          # left-pad so the last position is always the decision point (causal LM)
    return torch.from_numpy(x).to(dev)


def run_once(a, tr, va, tests, lr, seed, vocab, dev, epochs=None):
    torch.manual_seed(seed)
    m = build(a.arch, a.size, vocab, ctx=512).to(dev)
    if a.run != "scratch":
        m.load_state_dict(torch.load(Path(a.run) / "student.pt", map_location=dev))
    head = nn.Linear(m.norm.normalized_shape[0], len(LABELS)).to(dev)
    opt = torch.optim.AdamW(list(m.parameters()) + list(head.parameters()), lr=lr, weight_decay=0.01)
    X, y = tr; best = (-1, None)
    def predict(xs):
        m.eval(); P = []
        with torch.no_grad():
            for i in range(0, len(xs), 64):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    f = m.feats(pad(xs[i:i + 64], dev))[:, -1]
                P.append(head(f.float()).argmax(-1).cpu())
        m.train(); return torch.cat(P).numpy()
    rng = np.random.default_rng(seed)
    for ep in range(epochs or a.epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 32):
            idx = perm[i:i + 32]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                f = m.feats(pad([X[j] for j in idx], dev))[:, -1]
            loss = F.cross_entropy(head(f.float()), torch.tensor(y[idx]).to(dev))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        acc = float((predict(va[0]) == va[1]).mean())
        if acc > best[0]:
            best = (acc, {k: v.clone() for k, v in m.state_dict().items()}, {k: v.clone() for k, v in head.state_dict().items()})
    m.load_state_dict(best[1]); head.load_state_dict(best[2])
    return best[0], {name: (predict(x) == yy).astype(int).tolist() for name, (x, yy) in tests.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--arch", required=True); ap.add_argument("--size", type=float, required=True)
    ap.add_argument("--bench", required=True); ap.add_argument("--tok", required=True); ap.add_argument("--s2t")
    ap.add_argument("--vocab", type=int, default=32768); ap.add_argument("--ood"); ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--out", required=True)
    ap.add_argument("--max_train", type=int, default=6000); ap.add_argument("--sel_epochs", type=int, default=2)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok); dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.run == "scratch" and not a.s2t:
        raise SystemExit("--s2t required so that all arms share the same reduced vocabulary mapping")
    s2t = np.load(a.s2t); t2s = np.zeros(max(s2t.max() + 1, 248077), np.int64); t2s[s2t[1:]] = np.arange(1, len(s2t))
    tr_e, va_e, te_e = (load_split(a.bench, s) for s in ("train", "val", "test"))
    mk = lambda ex: (encode(ex, tok, t2s), np.array([L2I[e.label] for e in ex]))
    import random
    tr_e = [e for e in tr_e if e.label in L2I]; va_e = [e for e in va_e if e.label in L2I]
    if len(tr_e) > a.max_train:   # pre-registered: seeded subsample, same rows for every arm
        tr_e = random.Random(105).sample(tr_e, a.max_train)
    if len(va_e) > 2000:
        va_e = random.Random(106).sample(va_e, 2000)
    tr, va = mk(tr_e), mk(va_e)
    tests = {"test": mk([e for e in te_e if e.label in L2I])}
    if a.ood:
        tests["ood"] = mk([e for e in load_split(a.ood, "test") if e.label in L2I])
    res = {"args": vars(a), "seeds": []}
    for seed in range(a.seeds):
        best_lr = max(((run_once(a, tr, va, {}, lr, seed, a.vocab, dev, a.sel_epochs)[0], lr) for lr in (3e-4, 1e-3, 3e-3)))[1] if seed == 0 else res["seeds"][0]["lr"]
        vacc, correct = run_once(a, tr, va, tests, best_lr, seed, a.vocab, dev)
        res["seeds"].append({"seed": seed, "lr": best_lr, "val_acc": vacc, "correct": correct,
                             "acc": {k: float(np.mean(v)) for k, v in correct.items()}})
        print(json.dumps({"seed": seed, "lr": best_lr, "val": vacc, **res["seeds"][-1]["acc"]}), flush=True)
    Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
