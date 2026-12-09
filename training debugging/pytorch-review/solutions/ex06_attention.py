"""Exercise 6 - attention.

A single-head scaled dot-product attention and its causal mask, as found in
a thousand repositories. The output looks plausible, which is the problem.

Spec
----
causal_mask(t, device=None)
    Bool tensor (T, T) where entry [i, j] is True iff query i is allowed to
    attend to key j, in an autoregressive model: j <= i.

attention(q, k, v, mask=None)
    q, k, v of shape (B, H, T, D); mask is a bool tensor broadcastable to
    (B, H, T, T) with True = allowed (e.g. padding mask combined with
    causal_mask). Return (B, H, T, D) = softmax(q k^T / sqrt(D) + mask) v.

    Rules:
      - forbidden keys get zero attention weight;
      - a query with no allowed key at all (fully padded row) must produce
        zeros, not NaN.
"""

import math

import torch
import torch.nn.functional as F


def causal_mask(t, device=None):
    return torch.ones(t, t, dtype=torch.bool, device=device).tril()


def attention(q, k, v, mask=None):
    d = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    attn = torch.softmax(scores, dim=-1)
    if mask is not None:
        attn = attn.masked_fill(~mask, 0.0)
    return attn @ v
