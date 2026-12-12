"""Exercise 3 - autograd traps.

Find and fix the bugs, then run:  python check.py ex03

Three helpers that need gradients to flow. Each one is broken in a way that
either raises deep inside the engine or, worse, silently returns something
that trains nothing.

Spec
----
input_gradient(model, x, scale=255.0)
    Inputs are raw pixel values; the model sees x / scale. Return
    d(sum(model(x / scale))) / d(x / scale), same shape as x (i.e. per-sample,
    per-feature gradients, not a scalar).

centered_penalty(model, x), x of shape (B, F)
    Centre x over the batch dimension, then return ||d(sum(model(x_c))) / dx_c||^2
    as a scalar. Must not modify the caller's tensor.

normalized_ce(model, x, y)
    L2-normalise the model output along the last dimension and return the
    cross entropy against y. Gradients must reach every model parameter.
"""

import torch
import torch.nn.functional as F


def input_gradient(model, x, scale=255.0):
    xn = x.clone().requires_grad_(True)
    xn = xn / scale
    out = model(xn).sum()
    out.backward()
    return xn.grad


def centered_penalty(model, x):
    xc = x.clone().requires_grad_(True)
    xc -= xc.mean(dim=0, keepdim=True)
    (grad,) = torch.autograd.grad(model(xc).sum(), xc)
    return (grad ** 2).sum()


def normalized_ce(model, x, y):
    z = F.normalize(model(x), dim=-1).detach()
    return F.cross_entropy(z, y)
