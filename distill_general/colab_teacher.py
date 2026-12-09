#!/usr/bin/env python3
"""Runs ON the Colab A100 VM. Teacher (Qwen4-35B-A3B) extraction with vLLM, deterministic and resumable by shard index.

  python colab_teacher.py probe                         GPU/RAM/disk, picks checkpoint (FP8 if >= 70 GB VRAM, else W4A16-FP8PLE)
  python colab_teacher.py bench   --minutes 10          throughput of prompt scoring (prompt_logprobs=16) on real packed data
  python colab_teacher.py score   --seqs seqs.npy --shard-size 2048 --out /content/shards [--skip done.txt]
  python colab_teacher.py gen     --prompts prompts_ids.jsonl --out /content/gen       teacher responses (sequence-level KD)
  python colab_teacher.py hidden  --seqs seqs.npy --n 4096 --out /content/hidden        final-layer hidden states, random-projected to 256-d
  python colab_teacher.py items   --items items.jsonl --out /content/items_scores.jsonl  log-likelihood of eval continuations (MMLU/HellaSwag)

Writes nothing outside --out. No credentials are needed (public Apache-2.0 weights). Every shard file is written atomically
(tmp + rename) so a box-side poller can download finished shards while the job continues.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

K = 16
CKPT = {"fp8": "Qwen/Qwen4-35B-A3B-FP8", "w4a16": "Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE"}


def gpu_mem_gb():
    out = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout
    name, mem = out.strip().split(", ")
    return name, float(mem) / 1024


def pick(ckpt=None):
    if ckpt:
        return ckpt
    name, mem = gpu_mem_gb()
    return "fp8" if mem >= 70 else "w4a16"


def make_llm(ckpt, maxlen=520, embed=False, util=0.90):
    from vllm import LLM
    kw = dict(model=CKPT[ckpt], trust_remote_code=True, max_model_len=maxlen, gpu_memory_utilization=util,
              enable_prefix_caching=False, max_num_batched_tokens=int(os.environ.get("MAX_BATCHED", "4096")), max_num_seqs=64, seed=0)
    extra = json.loads(os.environ.get("VLLM_EXTRA", "{}"))
    kw.update(extra)
    if embed:
        kw.update(runner="pooling", convert="embed", pooler_config={"pooling_type": "ALL", "normalize": False})
    try:
        return LLM(language_model_only=True, **kw)
    except TypeError:
        return LLM(**kw)


def save_atomic(path: Path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def to_arrays(outs, seqs):
    N, T = seqs.shape
    topi = np.zeros((N, T, K), np.int32); topl = np.full((N, T, K), -30.0, np.float16)
    tlp = np.zeros((N, T), np.float16); mask = np.zeros((N, T), np.uint8)
    for i, o in enumerate(outs):
        pl = o.prompt_logprobs
        for t in range(1, T):
            d = pl[t]
            if not d:
                continue
            items = sorted(d.items(), key=lambda kv: -kv[1].logprob)[:K]
            for j, (tid, lp) in enumerate(items):
                topi[i, t - 1, j] = tid; topl[i, t - 1, j] = lp.logprob
            act = d.get(int(seqs[i, t]))
            tlp[i, t - 1] = act.logprob if act is not None else -30.0
            mask[i, t - 1] = 1
    return topi, topl, tlp, mask


def score(llm, seqs):
    from vllm import SamplingParams
    sp = SamplingParams(max_tokens=1, prompt_logprobs=K, temperature=1.0)
    outs = llm.generate([{"prompt_token_ids": s.tolist()} for s in seqs], sp, use_tqdm=False)
    return to_arrays(outs, seqs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode")
    ap.add_argument("--ckpt"); ap.add_argument("--seqs"); ap.add_argument("--out", default="/content/out")
    ap.add_argument("--shard-size", type=int, default=2048); ap.add_argument("--skip"); ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--prompts"); ap.add_argument("--n", type=int, default=4096); ap.add_argument("--items")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--stop", type=int, default=10**9)
    ap.add_argument("--max-new", type=int, default=640)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "probe":
        name, mem = gpu_mem_gb()
        free = subprocess.run("free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout.split()
        print(json.dumps({"gpu": name, "vram_gb": round(mem, 1), "ram_gb": int(free[1]), "cpus": os.cpu_count(),
                          "disk_free_gb": shutil.disk_usage("/content").free // 2**30, "ckpt": pick(a.ckpt)}))
        return
    ckpt = pick(a.ckpt); t_load = time.time()
    if a.mode == "hidden":
        import torch
        llm = make_llm(ckpt, embed=True); seqs = np.load(a.seqs)[: a.n]
        R = None
        for b in range(0, len(seqs), 256):
            res = llm.encode([{"prompt_token_ids": s.tolist()} for s in seqs[b:b + 256]], use_tqdm=False)
            H = torch.stack([torch.as_tensor(r.outputs.data) for r in res]).float().cuda()      # (B, T, d)
            if R is None:
                g = torch.Generator(device="cuda").manual_seed(105)
                R = torch.randn(H.shape[-1], 256, generator=g, device="cuda") / 16.0
                np.save(out / "projection_seed105_shape.npy", np.array(R.shape))
            save_atomic(out / f"hid_{b // 256:05d}.npz", h=(H @ R).half().cpu().numpy(), ids=seqs[b:b + 256].astype(np.int32), start=np.array([b]))
        print(json.dumps({"hidden_dim": int(R.shape[0]), "seqs": len(seqs)}))
        return
    maxlen = 520
    if a.mode == "gen":
        maxlen = max(520, a.max_new + 1024)
    elif a.mode == "items":
        # GB-130: 28 of 8000 eval items (7 MMLU questions x 4 options) are 522..637 tokens, > 520. Raise the context for the
        # items pass only (to the longest item, rounded up to 64) instead of truncating, so no eval item is changed or dropped.
        # Scoring the full sequence does not depend on max_model_len, so the 7972 shorter items are unaffected.
        L = max(len(it["ctx"]) + len(it["cont"]) for it in (json.loads(l) for l in open(a.items)))
        maxlen = max(520, -(-L // 64) * 64)
        print(json.dumps({"items_max_len": L, "max_model_len": maxlen}), flush=True)
    llm = make_llm(ckpt, maxlen=maxlen)
    print(json.dumps({"ckpt": CKPT[ckpt], "load_s": round(time.time() - t_load)}), flush=True)
    if a.mode == "bench":
        seqs = np.load(a.seqs); done = 0; t0 = time.time(); i = 0; rec = []
        while time.time() - t0 < a.minutes * 60 and i < len(seqs):
            b = seqs[i:i + 256]; t1 = time.time(); topi, topl, tlp, mask = score(llm, b); dt = time.time() - t1
            done += b.size; i += 256
            cover = float(np.exp(topl.astype(np.float32)).sum(-1)[mask.astype(bool)].mean())
            rec.append({"tok": int(b.size), "s": round(dt, 2), "tok_s": round(b.size / dt), "top16_mass": round(cover, 4)})
            print(json.dumps(rec[-1]), flush=True)
        el = time.time() - t0
        print(json.dumps({"bench_tokens": done, "seconds": round(el), "tok_per_s": round(done / el), "ckpt": CKPT[ckpt]}))
        return
    if a.mode == "score":
        seqs = np.load(a.seqs); S = a.shard_size; n_sh = (len(seqs) + S - 1) // S
        skip = set(open(a.skip).read().split()) if a.skip and Path(a.skip).exists() else set()
        for k in range(max(0, a.start), min(n_sh, a.stop)):
            name = f"shard_{k:05d}.npz"
            if name in skip or (out / name).exists():
                continue
            b = seqs[k * S:(k + 1) * S]; t1 = time.time()
            topi, topl, tlp, mask = score(llm, b)
            save_atomic(out / name, ids=b.astype(np.int32), topi=topi, topl=topl, tlp=tlp, mask=mask,
                        meta=np.array(json.dumps({"teacher": CKPT[ckpt], "k": K, "shard": k})))
            print(json.dumps({"shard": k, "of": n_sh, "s": round(time.time() - t1), "tok_s": round(b.size / (time.time() - t1))}), flush=True)
        return
    if a.mode == "gen":
        from vllm import SamplingParams
        rows = [json.loads(l) for l in open(a.prompts)]
        sp = SamplingParams(max_tokens=a.max_new, temperature=0.7, top_p=0.9, seed=105)
        for b in range(0, len(rows), 1024):
            path = out / f"gen_{b // 1024:05d}.jsonl"
            if path.exists():
                continue
            chunk = rows[b:b + 1024]; t1 = time.time()
            outs = llm.generate([{"prompt_token_ids": r["ids"]} for r in chunk], sp, use_tqdm=False)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w") as fh:
                for r, o in zip(chunk, outs):
                    fh.write(json.dumps({"id": r["id"], "prompt_ids": r["ids"], "out_ids": list(o.outputs[0].token_ids),
                                         "finish": o.outputs[0].finish_reason}) + "\n")
            os.replace(tmp, path)
            ntok = sum(len(o.outputs[0].token_ids) for o in outs)
            print(json.dumps({"gen_chunk": b // 1024, "new_tokens": ntok, "s": round(time.time() - t1), "tok_s": round(ntok / (time.time() - t1))}), flush=True)
        return
    if a.mode == "items":
        from vllm import SamplingParams
        items = [json.loads(l) for l in open(a.items)]
        sp = SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=1.0)
        outs = llm.generate([{"prompt_token_ids": it["ctx"] + it["cont"]} for it in items], sp, use_tqdm=False)
        tmp = out / "items_scores.jsonl.tmp"
        with open(tmp, "w") as fh:
            for it, o in zip(items, outs):
                n = len(it["ctx"]); lps = [o.prompt_logprobs[n + j][tid].logprob for j, tid in enumerate(it["cont"])]
                fh.write(json.dumps({"id": it["id"], "ll": sum(lps), "n": len(lps)}) + "\n")
        os.replace(tmp, out / "items_scores.jsonl")   # atomic, so the box poller never persists a half-written file
        print("items", len(items))


if __name__ == "__main__":
    main()
