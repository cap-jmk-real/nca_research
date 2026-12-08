"""Student language models for the GB-105 distillation scaling study.

CausalNCA : 1D causal neural cellular automaton over tokens (paper-style: fixed observation per cell,
            tied gated residual update applied K times, perception = identity, causal local mean,
            difference, causal cumulative mean).
TransformerLM : GPT-style pre-LN decoder, same tied embedding interface.

Size = NON-embedding parameters (embedding and output tie are reported separately).
Compute per token is reported separately because a tied NCA reuses its weights K times.
Causality is unit-tested in test_models.py (changing a future token never changes past logits).
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalNCA(nn.Module):
    def __init__(self, vocab: int, d_emb: int, hidden: int, upd: int, steps: int, radius: int = 3, ctx: int = 1024):
        super().__init__()
        self.vocab, self.hidden, self.steps, self.radius = vocab, hidden, steps, radius
        self.emb = nn.Embedding(vocab, d_emb)                       # counted as embedding
        nn.init.normal_(self.emb.weight, std=0.02)
        self.obs = nn.Linear(d_emb, hidden, bias=False)             # fixed per-cell observation o_t
        self.step_embed = nn.Parameter(torch.zeros(steps, hidden))
        c = 2 * hidden                                              # x = [o ; h + e_n]
        self.w1 = nn.Linear(4 * c, upd)                             # perception: x, local mean, x-mean, cummean
        self.w2 = nn.Linear(upd, 2 * hidden, bias=False)
        nn.init.zeros_(self.w2.weight)                              # identity at init, as in the paper
        self.out = nn.Linear(hidden, d_emb, bias=False)             # tied readout through the embedding
        self.norm = nn.LayerNorm(hidden)

    def _perceive(self, x):                                         # x: (B, T, C)
        b, t, c = x.shape
        pad = F.pad(x.transpose(1, 2), (self.radius, 0))            # left pad only -> causal
        loc = F.avg_pool1d(pad, self.radius + 1, stride=1).transpose(1, 2)
        cum = x.cumsum(1) / torch.arange(1, t + 1, device=x.device, dtype=x.dtype).view(1, t, 1)
        return torch.cat((x, loc, x - loc, cum), -1)

    def forward(self, ids, steps: int | None = None):
        return self.logits(self.feats(ids, steps))

    def logits(self, f):
        return self.out(f) @ self.emb.weight.t()

    def feats(self, ids, steps: int | None = None):
        o = self.obs(F.layer_norm(self.emb(ids), (self.emb.embedding_dim,)))
        h = torch.zeros_like(o)
        for n in range(self.steps if steps is None else steps):
            x = torch.cat((o, h + self.step_embed[min(n, self.steps - 1)]), -1)
            d, g = self.w2(F.relu(self.w1(self._perceive(x)))).chunk(2, -1)
            h = h + torch.sigmoid(g) * d
        return self.norm(h)

    def flops_per_token(self):                                      # forward, multiply-adds x2
        per_step = 2 * (self.w1.weight.numel() + self.w2.weight.numel())
        return self.steps * per_step + 2 * (self.obs.weight.numel() + self.out.weight.numel() + self.vocab * self.emb.embedding_dim)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)
        self.heads = heads

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(a)
        return x + self.down(F.gelu(self.up(self.n2(x))))


class TransformerLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, ctx: int = 1024):
        super().__init__()
        self.vocab, self.d = vocab, d
        self.emb = nn.Embedding(vocab, d)                           # tied, counted as embedding
        nn.init.normal_(self.emb.weight, std=0.02)
        self.pos = nn.Parameter(torch.zeros(ctx, d))                # counted as embedding
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, ids):
        return self.logits(self.feats(ids))

    def logits(self, f):
        return f @ self.emb.weight.t()

    def feats(self, ids):
        x = self.emb(ids) + self.pos[: ids.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.norm(x)

    def flops_per_token(self, ctx: int = 512):
        n = sum(p.numel() for b in self.blocks for p in b.parameters())
        return 2 * n + 2 * self.vocab * self.d + 4 * len(self.blocks) * self.d * ctx // 2


def n_params(model):
    emb = sum(p.numel() for n, p in model.named_parameters() if n in ("emb.weight", "pos"))
    tot = sum(p.numel() for p in model.parameters())
    return {"non_embedding": tot - emb, "embedding": emb, "total": tot}


def build(kind: str, target_non_emb: float, vocab: int, ctx: int = 1024, steps: int = 12, d_emb: int = 128):
    """Pick the config whose non-embedding parameter count is closest to the target."""
    best = None
    if kind == "nca":
        for hidden in range(16, 2400, 8):
            upd = 4 * hidden
            # analytic non-embedding count: obs + step_embed + w1(+bias) + w2 + LayerNorm + out
            cnt = d_emb * hidden + steps * hidden + 8 * hidden * upd + upd + upd * 2 * hidden + 2 * hidden + hidden * d_emb
            if best is None or abs(cnt - target_non_emb) < abs(best[0] - target_non_emb):
                best = (cnt, dict(hidden=hidden, upd=upd))
        return CausalNCA(vocab=vocab, d_emb=d_emb, steps=steps, ctx=ctx, **best[1])
    layers_for = lambda n: 2 if n < 1e6 else 4 if n < 5e6 else 6 if n < 3e7 else 8 if n < 7e7 else 12
    L = layers_for(target_non_emb)
    for d in range(32, 1536, 16):
        heads = max(1, d // 64) if d >= 64 else 1
        if d % heads:
            continue
        cnt = L * (12 * d * d + 4 * d)
        if best is None or abs(cnt - target_non_emb) < abs(best[0] - target_non_emb):
            best = (cnt, dict(d=d, layers=L, heads=heads))
    return TransformerLM(vocab=vocab, ctx=ctx, **best[1])
