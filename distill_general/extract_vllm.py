#!/usr/bin/env python3
"""Teacher extraction with vLLM prompt_logprobs (fast path: one forward pass per sequence, no generation).
NOT RUN YET. Needs a GPU host with vLLM >= 0.36 (image vllm/vllm-openai:qwen4), Qwen/Qwen4-35B-A3B-FP8 (Apache-2.0).
Teacher-size axis: run the same script with Qwen3.5-{0.8B,2B,4B,9B,27B} (same BPE text->id mapping, verified for a code/text sample).

  extract_vllm.py --model Qwen/Qwen4-35B-A3B-FP8 --corpus corpus/train.jsonl --out shards/ --k 16 --seqlen 512 [--limit-tokens 50e6]

corpus rows: {"text": "...", "source": "..."}; documents are tokenised, packed to --seqlen with a BOS-equivalent separator.
Greedy-free: we only score given text (prompt_logprobs), so sequence-level KD data (teacher-generated) is scored the same way.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from shards import save_shard


def packed(corpus, tok, seqlen, limit):
    buf, n = [], 0
    for line in open(corpus):
        buf += tok.encode(json.loads(line)["text"]).ids + [tok.token_to_id("<|endoftext|>") or 0]
        while len(buf) >= seqlen:
            yield buf[:seqlen]; buf = buf[seqlen:]; n += seqlen
            if n >= limit:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tok", required=True); ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=16); ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--limit-tokens", type=float, default=50e6); ap.add_argument("--shard", type=int, default=8192)
    ap.add_argument("--tp", type=int, default=1)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    from vllm import LLM, SamplingParams
    tok = Tokenizer.from_file(a.tok); Path(a.out).mkdir(parents=True, exist_ok=True)
    llm = LLM(a.model, tensor_parallel_size=a.tp, max_model_len=a.seqlen + 8, enable_prefix_caching=False)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=a.k, temperature=1.0)
    seqs, shard_i = [], 0
    def flush():
        nonlocal seqs, shard_i
        outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sp)
        N, T = len(seqs), a.seqlen
        ids = np.array(seqs, np.int32); topi = np.zeros((N, T, a.k), np.int32); topl = np.full((N, T, a.k), -30, np.float16)
        tlp = np.zeros((N, T), np.float16); mask = np.zeros((N, T), np.uint8)
        for i, o in enumerate(outs):
            # prompt_logprobs[t] = distribution over token t GIVEN tokens < t. Shift so position t-1 holds the next-token dist.
            for t in range(1, T):
                d = o.prompt_logprobs[t]
                top = sorted(((lp.logprob, tid) for tid, lp in d.items() if lp.rank is None or lp.rank <= a.k), reverse=True)[: a.k]
                for j, (lp, tid) in enumerate(top):
                    topi[i, t - 1, j], topl[i, t - 1, j] = tid, lp
                tlp[i, t - 1] = d[seqs[i][t]].logprob; mask[i, t - 1] = 1
        save_shard(Path(a.out) / f"shard_{shard_i:05d}.npz", ids, topi, topl, tlp, mask,
                   {"teacher": a.model, "k": a.k, "seqlen": T, "corpus": a.corpus})
        shard_i += 1; seqs = []
    for s in packed(a.corpus, tok, a.seqlen, a.limit_tokens):
        seqs.append(s)
        if len(seqs) == a.shard:
            flush()
    if seqs:
        flush()


if __name__ == "__main__":
    main()
