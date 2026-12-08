#!/usr/bin/env python3
"""Stage 1: general distillation of the teacher into a student LM. Resumable, deterministic seeds.

  train_stage1.py --arch nca|transformer --size 3e6 --mode kd|ce|kd+ce --shards 'DIR/train_*.npz' --val 'DIR/val_*.npz'
                  --tokens 50e6 --out RUN_DIR [--vocab 32768] [--alpha 0.5] [--synthetic]

Logs jsonl: step, tokens, train loss, held-out teacher-KL (top-k), held-out student CE (nats/token), teacher CE (from tlp).
--synthetic builds a tiny fake teacher (random transformer) to smoke-test the whole path on CPU, no real data.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from models import build, n_params
from kd import kd_loss, map_topk
from shards import load_shards, build_vocab_map


def to_batch(sh, t2s, unk, sel, dev):
    ids_t = sh["ids"][sel]
    sid = torch.from_numpy(t2s[ids_t]).to(dev)
    ti, tp = map_topk(sh["topi"][sel], sh["topl"][sel], t2s, unk)
    return sid, torch.from_numpy(ti).to(dev), torch.from_numpy(tp).to(dev), torch.from_numpy(sh["mask"][sel].astype(bool)).to(dev), \
        torch.from_numpy(sh["tlp"][sel].astype(np.float32)).to(dev)


@torch.no_grad()
def evaluate(model, shards, t2s, unk, dev, max_seq=512):
    model.eval(); kl = ce = tce = n = 0.0
    for sh in shards:
        for i in range(0, min(len(sh["ids"]), max_seq), 8):
            sel = slice(i, i + 8)
            sid, ti, tp, m, tlp = to_batch(sh, t2s, unk, sel, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(sid)
            msk = m[:, :-1]
            kl += kd_loss(lg[:, :-1], ti[:, :-1], tp[:, :-1], msk).item() * msk.sum().item()
            ce += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(), sid[:, 1:].reshape(-1), reduction="none").view_as(msk)[msk].sum().item()
            tce += (-tlp[:, :-1])[msk].sum().item(); n += msk.sum().item()
    model.train()
    return dict(val_kl=kl / n, val_ce=ce / n, val_ppl=math.exp(ce / n), teacher_ce=tce / n, teacher_ppl=math.exp(tce / n))


def synthetic_shards(vocab_t, n_seq, T, k, seed):
    """Fake teacher: a fixed random bigram-ish transformer over a small vocab; returns shard dict(s)."""
    W = torch.randn(vocab_t, vocab_t, generator=torch.Generator().manual_seed(0)) * 2.0   # same teacher for all splits
    g = torch.Generator().manual_seed(seed)
    ids = torch.zeros(n_seq, T, dtype=torch.long); ids[:, 0] = torch.randint(0, vocab_t, (n_seq,), generator=g)
    for t in range(1, T):
        ids[:, t] = torch.multinomial(F.softmax(W[ids[:, t - 1]], -1), 1, generator=g).squeeze(1)
    lp = F.log_softmax(W[ids], -1)
    topl, topi = lp.topk(k, -1)
    tlp = lp.gather(-1, torch.cat((ids[:, 1:], ids[:, :1]), 1).unsqueeze(-1)).squeeze(-1)
    return {"ids": ids.numpy().astype(np.int32), "topi": topi.numpy().astype(np.int32), "topl": topl.numpy().astype(np.float16),
            "tlp": tlp.numpy().astype(np.float16), "mask": np.ones((n_seq, T), np.uint8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True); ap.add_argument("--size", type=float, required=True)
    ap.add_argument("--mode", default="kd"); ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--shards"); ap.add_argument("--val"); ap.add_argument("--tokens", type=float, default=50e6)
    ap.add_argument("--out", required=True); ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--accum", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--vocab_counts", help="npy of token counts over the training corpus (teacher vocab)")
    ap.add_argument("--hidden", help="glob of teacher hidden-state files (hid_*.npz: ids, h projected to 256-d); enables the ablation")
    ap.add_argument("--beta", type=float, default=1.0, help="weight of the hidden-state cosine loss")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(int(os.environ.get("NT", "4")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.synthetic:
        V = 64; tr = [synthetic_shards(V, 4096, 64, 8, 1)]; va = [synthetic_shards(V, 64, 64, 8, 2)]
        t2s = np.arange(V); unk = 0; vocab = V
    else:
        tr = [sh for pat in a.shards.split(",") for sh in load_shards(pat)]; va = [sh for pat in a.val.split(",") for sh in load_shards(pat)]
        counts = np.load(a.vocab_counts); t2s, s2t = build_vocab_map(counts, a.vocab); unk = 0; vocab = a.vocab
        np.save(out / "s2t.npy", s2t)
    model = build(a.arch, a.size, vocab, ctx=max(sh["ids"].shape[1] for sh in tr)).to(dev)
    info = dict(vars(a), params=n_params(model), flops_per_token=model.flops_per_token(), device=dev)
    (out / "config.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info), flush=True)
    hid = None
    if a.hidden:   # ablation (Julian 2026-12-08): match teacher final-layer hidden states through a learned projection
        import glob
        hs = [np.load(p) for p in sorted(glob.glob(a.hidden))]
        hid = (np.concatenate([z["ids"] for z in hs]), np.concatenate([z["h"] for z in hs]))
        proj = torch.nn.Linear(model.norm.normalized_shape[0], hid[1].shape[-1]).to(dev)
        model.add_module("hid_proj", proj)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    T = tr[0]["ids"].shape[1]; steps = int(a.tokens // (a.bs * a.accum * T)); warm = max(10, steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    log = open(out / "log.jsonl", "a"); t0 = time.time(); rng = np.random.default_rng(a.seed)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):   # micro-batches keep the 32k-vocab logits inside 12 GB
            sh = tr[rng.integers(len(tr))]; sel = np.sort(rng.choice(len(sh["ids"]), a.bs, replace=False))
            sid, ti, tp, m, _ = to_batch(sh, t2s, unk, sel, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(sid)
            msk = m[:, :-1]
            loss_kd = kd_loss(lg[:, :-1], ti[:, :-1], tp[:, :-1], msk)
            loss_ce = F.cross_entropy(lg[:, :-1].reshape(-1, vocab).float(), sid[:, 1:].reshape(-1), reduction="none").view_as(msk)[msk].mean()
            loss = {"kd": loss_kd, "ce": loss_ce, "kd+ce": a.alpha * loss_kd + (1 - a.alpha) * loss_ce}[a.mode]
            del lg
            if hid is not None:
                j = rng.choice(len(hid[0]), max(2, a.bs // 4), replace=False)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    f = model.feats(torch.from_numpy(t2s[hid[0][j]]).to(dev))
                f = f.float()
                ht = torch.from_numpy(hid[1][j].astype(np.float32)).to(dev)
                loss_h = (1 - F.cosine_similarity(model.hid_proj(f), ht, dim=-1)).mean()
                loss = loss + a.beta * loss_h
            (loss / a.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            rec = dict(step=step, tokens=(step + 1) * a.bs * a.accum * T, loss=loss.item(), train_kl=loss_kd.item(), sec=time.time() - t0)
            if step % max(1, steps // 5) == 0 or step == steps - 1:
                rec.update(evaluate(model, va, t2s, unk, dev))
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("hid_proj")}   # projection is training-only
    torch.save(sd, out / "student.pt")


if __name__ == "__main__":
    main()
