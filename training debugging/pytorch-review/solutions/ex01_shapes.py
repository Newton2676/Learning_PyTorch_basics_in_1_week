"""Exercise 1 - shapes and broadcasting.

A feature-extraction stack for a tabular classifier, plus two tensor helpers
used by the transformer blocks. Everything runs on the happy path in the
author's notebook; in review you are asked to check it.

Spec
----
MLP(in_dim, hidden, out_dim)
    Linear(in_dim -> hidden) -> ReLU
    -> Linear(hidden -> hidden) -> ReLU
    -> Linear(hidden -> out_dim)

flatten_heads(x), x of shape (B, H, T, D)
    Return (B, T, H*D) where the features of position t are laid out head by
    head: [head0_d0, head0_d1, ..., head1_d0, ...].

masked_mean(x, mask), x of shape (B, T, D), mask bool of shape (B, T)
    Return (B, D): the mean of the positions where mask is True. A sequence
    with no valid position must give zeros (no NaN).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim=64, hidden=32, out_dim=10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def flatten_heads(x):
    b, h, t, d = x.shape
    x = x.transpose(1, 2).contiguous()
    return x.view(b, t, h * d)


def masked_mean(x, mask):
    m = mask.to(x.dtype).unsqueeze(-1)
    total = (x * m).sum(dim=1)
    count = m.sum(dim=1).clamp_min(1.0)
    return total / count
