"""Token-level KL distillation from teacher top-k logprobs (+ tail mass), and teacher id mapping.

Teacher stores per position: top-k token ids (teacher vocab) and logprobs. The student uses a reduced vocab,
so teacher ids are mapped (ids outside the reduced vocab collapse into UNK; their probability mass is summed
into the first UNK slot). The residual mass (1 - sum top-k) is matched as one extra "rest" outcome.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


def map_topk(ids: np.ndarray, lp: np.ndarray, t2s: np.ndarray, unk: int):
    """ids,lp: (..., K) teacher ids / logprobs. t2s: teacher id -> student id (unk for dropped). Returns (ids', p')."""
    sid = t2s[ids]
    p = np.exp(lp.astype(np.float32))
    out_p = p.copy()
    is_unk = sid == unk
    if is_unk.any():
        first = np.argmax(is_unk, axis=-1)
        has = is_unk.any(-1)
        tot = np.where(is_unk, p, 0).sum(-1)
        out_p = np.where(is_unk, 0.0, p)
        rows = np.nonzero(has)
        out_p[rows + (first[rows],)] = tot[rows]
    return sid.astype(np.int64), out_p


def kd_loss(logits: torch.Tensor, ids: torch.Tensor, p_t: torch.Tensor, mask: torch.Tensor, tau: float = 1.0):
    """logits (B,T,V); ids/p_t (B,T,K) student-vocab ids and teacher probs; mask (B,T) bool. Mean KL over valid positions."""
    logp = F.log_softmax(logits.float() / tau, -1)
    lp_s = logp.gather(-1, ids)
    q_t = (1.0 - p_t.sum(-1)).clamp_min(1e-6)
    q_s = (1.0 - lp_s.exp().sum(-1)).clamp_min(1e-6)
    live = p_t > 0
    kl = torch.where(live, p_t * (torch.log(p_t.clamp_min(1e-12)) - lp_s), torch.zeros_like(p_t)).sum(-1)
    kl = kl + q_t * (torch.log(q_t) - torch.log(q_s))
    return (kl * mask).sum() / mask.sum().clamp_min(1) * tau * tau
