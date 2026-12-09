"""Exercise 8 - gradient accumulation.

Training on 4 micro-batches of 4, 4, 4 and 2 samples must produce the same
gradients as one big batch of 14.

Spec
----
accumulate_grads(model, batches)
    `batches` is a list of (xb, yb). Accumulate gradients so that after the
    call, every parameter p satisfies

        p.grad == grad of (mean over all samples of all batches of the
                           per-sample cross entropy)

    i.e. the reference is F.cross_entropy(model(X), Y) with X the concatenation
    of all micro-batches and Y the concatenation of all labels. Micro-batches do
    not necessarily have the same size.

    Calling it twice in a row gives the same gradients as calling it once.
    Return the total number of samples seen.
"""

import torch
import torch.nn.functional as F


def accumulate_grads(model, batches):
    model.zero_grad(set_to_none=True)
    total = sum(yb.numel() for _, yb in batches)
    for xb, yb in batches:
        loss = F.cross_entropy(model(xb), yb)  # mean over this micro-batch only
        (loss * (yb.numel() / total)).backward()
    return total
