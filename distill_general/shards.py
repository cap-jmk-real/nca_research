"""Teacher-logprob shard format (npz, one per ~16k sequences). Written by extract_*.py, read by train_stage1.py.

  ids   int32  (N, T)      token ids in TEACHER vocabulary (Qwen4 / Qwen3.5 BPE, 248k)
  topi  int32  (N, T, K)   teacher top-K ids for the distribution over the NEXT token after position t
  topl  float16(N, T, K)   their logprobs (natural log, tau=1)
  tlp   float16(N, T)      teacher logprob of the ACTUAL next token ids[t+1] (for teacher perplexity), last col = 0
  mask  uint8  (N, T)      1 where position t has a valid next-token target (0 on padding / prompt-only parts)
  meta  json string        teacher name, quant, k, source mix, sha of corpus manifest
"""
from __future__ import annotations
import glob, json
import numpy as np


def save_shard(path, ids, topi, topl, tlp, mask, meta: dict):
    np.savez_compressed(path, ids=ids.astype(np.int32), topi=topi.astype(np.int32), topl=topl.astype(np.float16),
                        tlp=tlp.astype(np.float16), mask=mask.astype(np.uint8), meta=json.dumps(meta))


def load_shards(pattern: str):
    for p in sorted(glob.glob(pattern)):
        z = np.load(p, allow_pickle=False)
        yield {k: z[k] for k in ("ids", "topi", "topl", "tlp", "mask")}


def build_vocab_map(counts: np.ndarray, size: int, teacher_vocab: int = 248077):
    """Reduced student vocab = `size` most frequent teacher ids in the training corpus (id 0 reserved as UNK).
    Returns t2s (teacher id -> student id) and s2t."""
    order = np.argsort(-counts)[: size - 1]
    t2s = np.zeros(teacher_vocab, dtype=np.int64)       # default UNK = 0
    t2s[order] = np.arange(1, size)
    s2t = np.concatenate(([0], order))
    return t2s, s2t
