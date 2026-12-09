"""Exercise 2 - silent numerics (no exception, wrong numbers).

Find and fix the bugs, then run:  python check.py ex02

Three utilities from a training script: the LR schedule, the input
normalisation and the accuracy metric. None of them crashes when it is wrong,
which is exactly why they are worth reviewing.

Spec
----
warmup_cosine_lr(step, total_steps, base_lr, warmup_steps, min_ratio=0.1)
    step < warmup_steps  -> linear warmup: base_lr * (step + 1) / warmup_steps
    otherwise            -> cosine decay from base_lr down to
                            min_ratio * base_lr at step == total_steps,
                            and no lower than min_ratio * base_lr after that.

standardize(x), x of shape (N, F)
    Normalise each column: (x - mean) / std, and never divide by zero: a column
    with zero variance must produce zeros, not inf or NaN.

accuracy(logits, targets, ignore_index=-100)
    Fraction of correct predictions among the positions that are not
    ignore_index. Positions equal to ignore_index are excluded from both the
    numerator and the denominator.
"""

import math

import torch


def warmup_cosine_lr(step, total_steps, base_lr, warmup_steps, min_ratio=0.1):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    span = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) // span)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


def standardize(x, eps=1e-8):
    mean = x.mean(dim=0)
    std = x.std(dim=0)
    return (x - mean) / std


def accuracy(logits, targets, ignore_index=-100):
    preds = logits.argmax(dim=-1)
    valid = targets != ignore_index
    correct = (preds[valid] == targets[valid]).sum()
    return (correct / targets.numel()).item()
