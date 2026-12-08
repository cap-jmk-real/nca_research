#!/usr/bin/env python3
"""Teacher extraction from an existing llama.cpp server via GENERATION only (the only mode the current munenori server supports:
it returns top-k logprobs for generated tokens, not for prompt tokens). Produces sequence-level KD data: teacher samples at
temperature 1 plus its top-k distribution at every generated position.  NOT RUN YET (needs Julian's go; ~39 tok/s, 1 slot).

  extract_llamacpp_gen.py --url http://10.63.81.100:8084 --prompts prompts.jsonl --out shards/ --k 16 --max-new 256

Read-only use of Arno's server (completion requests only). Never use port 8085. Resumable: skips prompt ids already in done.txt.
"""
import argparse, json, math, sys, urllib.request
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from shards import save_shard


def parse_completion(resp: dict, tok_to_id, k: int):
    """llama.cpp /completion with n_probs=k -> (ids, topi, topl, tlp) over the generated tokens."""
    ids, topi, topl, tlp = [], [], [], []
    for step in resp["completion_probabilities"]:
        tops = step.get("top_logprobs") or step.get("probs")
        row = sorted(((t.get("logprob", math.log(max(t.get("prob", 1e-12), 1e-12))), tok_to_id(t["token"])) for t in tops), reverse=True)[:k]
        ids.append(tok_to_id(step["token"])); topl.append([r[0] for r in row] + [-30.0] * (k - len(row)))
        topi.append([r[1] for r in row] + [0] * (k - len(row))); tlp.append(step.get("logprob", row[0][0]))
    return ids, topi, topl, tlp


def call(url, prompt, k, max_new):
    body = json.dumps({"prompt": prompt, "n_predict": max_new, "n_probs": k, "temperature": 1.0, "cache_prompt": True}).encode()
    req = urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--url", required=True); ap.add_argument("--prompts", required=True)
    ap.add_argument("--tok", required=True); ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()
    raise SystemExit("Scaffold: wire tok_to_id (llama.cpp returns token strings; map via tokenizer vocab) and run only after approval.")
