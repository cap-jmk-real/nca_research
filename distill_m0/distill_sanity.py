#!/usr/bin/env python3
"""GB-105 M0 sanity run: do the Qwen4 soft labels add signal beyond the gold labels?

Session-grouped 5-fold cross-validation WITHIN the M0-labelled test decisions of each source
(train folds = teacher-labelled, test fold = held out). Students:
  tree GNCA (paper architecture, ~51k params) and MLP, same cell features (TF-IDF/SVD-128 fitted on
  the training folds of that source only).
Loss per student: (1) gold hard labels, (2) teacher soft labels only, (3) hybrid alpha*KL(teacher) + (1-alpha)*CE(gold).
The teacher distribution is the permutation-averaged, renormalised option distribution from labels.jsonl;
labels missing from the returned top-20 get a small floor.
Also reported: teacher argmax accuracy, majority, and a prior-corrected teacher (T, prior weight fitted on
the training folds).

Usage: NCA_DATA_ROOT=... distill_sanity.py DECISIONS_JSONL LABELS_JSONL OUT_JSON [--seeds 3] [--epochs 60]
"""
from __future__ import annotations
import argparse, json, math, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage0")); sys.path.insert(0, str(HERE.parent))
import run_reviewer_experiments as R  # noqa: E402
from nca_text.model import GraphNCA  # noqa: E402
from nca_text.data import Example  # noqa: E402

LABELS = json.load(open(HERE.parent / "stage0" / "labels.json"))
L2I = {l: i for i, l in enumerate(LABELS)}
NC = len(LABELS)


def teacher_matrix(labels_path):
    by = defaultdict(list)
    for l in open(labels_path):
        if l.strip():
            r = json.loads(l); by[r["id"]].append(r)
    out = {}
    for did, rs in by.items():
        acc = np.zeros(NC)
        for r in rs:
            p = np.zeros(NC)
            floor = math.exp(min(r["logp"].values()) - 2.0) if r["logp"] else 1e-9
            for lab in LABELS:
                p[L2I[lab]] = math.exp(r["logp"][lab]) if lab in r["logp"] else floor
            acc += p / p.sum()
        out[did] = acc / len(rs)
    return out


def folds_by_session(sessions, k, seed):
    uniq = sorted(set(sessions)); random.Random(seed).shuffle(uniq)
    part = {s: i % k for i, s in enumerate(uniq)}
    return np.array([part[s] for s in sessions])


def train_student(kind, X, y, soft, mode, alpha, T, seed, epochs, dev, lr=1e-3, wd=1e-2, bs=128):
    torch.manual_seed(seed)
    obs_c = X.shape[1]
    if kind == "gnca":
        net = GraphNCA(obs_c=obs_c, hidden_c=16, n_classes=NC, steps=4, seq_len=X.shape[2], topology="tree", update_hidden=96)
    else:
        net = R.BaselineMLP(obs_c * X.shape[2], NC, hidden_dim=256)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(X).to(dev); yt = torch.from_numpy(y).to(dev)
    st = torch.from_numpy(soft).to(dev)
    g = torch.Generator().manual_seed(seed)
    n = len(y); steps = epochs * math.ceil(n / bs)
    for s in range(steps):
        idx = torch.randint(0, n, (bs,), generator=g).to(dev)
        logits = net(Xt[idx])
        ce = F.cross_entropy(logits, yt[idx])
        kd = F.kl_div(F.log_softmax(logits / T, 1), st[idx], reduction="batchmean") * T * T
        loss = ce if mode == "gold" else kd if mode == "teacher" else (1 - alpha) * ce + alpha * kd
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net, sum(p.numel() for p in net.parameters())


@torch.no_grad()
def predict(net, X, dev):
    net.eval()
    return net(torch.from_numpy(X).to(dev)).argmax(1).cpu().numpy()


def prior_correct(soft, T, prior, w):
    z = np.log(np.clip(soft, 1e-12, None)) / T + w * np.log(np.clip(prior, 1e-6, None))[None, :]
    z -= z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def boot(diffs, B=2000, seed=0):
    rng = random.Random(seed); n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(100 * ms[int(.025 * B)], 2), round(100 * ms[int(.975 * B)], 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("decisions"); ap.add_argument("labels"); ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tch = teacher_matrix(a.labels)
    dec = [json.loads(l) for l in open(a.decisions) if l.strip()]
    dec = [d for d in dec if d["id"] in tch]
    res = {"device": str(dev), "seeds": a.seeds, "epochs": a.epochs, "folds": a.folds, "sources": {}}
    t_start = time.time()
    for b in sorted({d["bench"] for d in dec}):
        rows = [d for d in dec if d["bench"] == b]
        exs = [Example(d["session_id"], d["gold"], d["goal"], [(t, r) for t, r in d["steps"]], b) for d in rows]
        y = np.array([L2I[d["gold"]] for d in rows])
        soft = np.stack([tch[d["id"]] for d in rows]).astype(np.float32)
        sess = [d["session_id"] for d in rows]
        acc = defaultdict(lambda: np.zeros(len(rows)))
        nparams = {}
        for seed in range(a.seeds):
            fold = folds_by_session(sess, a.folds, 1000 + seed)
            for f in range(a.folds):
                tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
                np.random.seed(seed)
                gt = R.fit_tfidf_svd([exs[i] for i in tr], seed)
                X = R.pack_aligned_trace(exs, L2I, gt)[0].astype(np.float32)
                maj = Counter(y[tr].tolist()).most_common(1)[0][0]
                acc["majority"][te] += (y[te] == maj) / a.seeds
                acc["teacher_argmax"][te] += (soft[te].argmax(1) == y[te]) / a.seeds
                prior = np.bincount(y[tr], minlength=NC) + 1.0; prior /= prior.sum()
                best = None
                for T in (0.5, 1, 1.5, 2, 3):
                    for w in (0, 0.5, 1, 1.5, 2):
                        s = (prior_correct(soft[tr], T, prior, w).argmax(1) == y[tr]).mean()
                        if best is None or s > best[0]:
                            best = (s, T, w)
                pc = prior_correct(soft[te], best[1], prior, best[2]).argmax(1)
                acc["teacher_prior_corrected"][te] += (pc == y[te]) / a.seeds
                for kind in ("gnca", "mlp"):
                    for mode, alpha in (("gold", 0.0), ("teacher", 1.0), ("hybrid50", 0.5), ("hybrid80", 0.8)):
                        net, npar = train_student(kind, X[tr], y[tr], soft[tr], "hybrid" if mode.startswith("hybrid") else mode,
                                                  alpha, 1.0, seed, a.epochs, dev)
                        nparams[kind] = npar
                        acc[f"{kind}_{mode}"][te] += (predict(net, X[te], dev) == y[te]) / a.seeds
        src = {"n_decisions": len(rows), "n_sessions": len(set(sess)), "params": nparams, "acc": {}}
        base = acc["gnca_gold"]; mb = acc["mlp_gold"]
        for k, v in acc.items():
            src["acc"][k] = {"top1": round(100 * float(v.mean()), 2)}
            if k != "gnca_gold":
                src["acc"][k]["minus_gnca_gold_pp"] = round(100 * float((v - base).mean()), 2)
                src["acc"][k]["ci95_paired_bootstrap"] = boot((v - base).tolist())
            if k.startswith("mlp_") and k != "mlp_gold":
                src["acc"][k]["minus_mlp_gold_pp"] = round(100 * float((v - mb).mean()), 2)
                src["acc"][k]["minus_mlp_gold_ci95"] = boot((v - mb).tolist())
        res["sources"][b] = src
        print(b, json.dumps({k: v["top1"] for k, v in src["acc"].items()}), flush=True)
    res["wall_s"] = round(time.time() - t_start, 1)
    json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
