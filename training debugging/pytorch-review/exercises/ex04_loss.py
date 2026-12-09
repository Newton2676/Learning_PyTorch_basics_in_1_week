"""Exercise 4 - loss mathematics.

Find and fix the bugs, then run:  python check.py ex04

A label-smoothed cross entropy written by hand because the author needed to
drop ignored positions and to inspect the per-sample values.

Spec
----
label_smoothed_ce(logits, targets, smoothing=0.1, ignore_index=-100)
    Must return exactly what
        F.cross_entropy(logits, targets, label_smoothing=smoothing,
                        ignore_index=ignore_index)
    returns: a scalar (0-dim tensor), the mean over the positions that are not
    ignore_index, computed from the logits (never from probabilities that have
    already been normalised, and never through log(0)).

    For reference, with C classes and eps = smoothing, the per-sample loss is
        (1 - eps) * (-log p[y]) + eps * mean_c(-log p[c])
"""

import torch
import torch.nn.functional as F


def label_smoothed_ce(logits, targets, smoothing=0.1, ignore_index=-100):
    probs = F.softmax(logits, dim=-1)
    logp = probs.log()
    safe = torch.where(targets == ignore_index, torch.zeros_like(targets), targets)
    nll = -logp.gather(1, safe.unsqueeze(1)).squeeze(1)
    smooth = -logp.mean(dim=-1)
    per_sample = nll + smoothing * smooth
    valid = targets != ignore_index
    return per_sample[valid].sum()
