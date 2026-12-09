"""Exercise 5 - the training loop.

This is the file everybody writes from memory, and the one reviewers read most
carefully.

Spec
----
build_model(dropout=0.5, in_dim=16, hidden=32, n_classes=4)
    Linear -> ReLU -> Dropout -> Linear.

train_step(model, opt, xb, yb)
    Exactly one optimisation step on one batch; returns the batch loss as a
    Python float. Two identical calls in a row must compute the same gradients
    as one call (i.e. no gradient accumulation leaking between steps).

evaluate(model, loader)
    Accuracy in [0, 1] as a float. Must be deterministic: two consecutive calls
    on the same model and loader return exactly the same number, even with
    dropout > 0. Must not build an autograd graph.

fit(model, loader, epochs, lr=0.1, gamma=0.5)
    Train for `epochs` epochs with SGD and a StepLR(step_size=1, gamma=gamma),
    i.e. the LR is `lr * gamma**epoch` during epoch `epoch`.
    Return a JSON-serialisable history: one dict per epoch with keys
    "epoch" (int), "loss" (float, last batch loss of the epoch),
    "val_acc" (float) and "lr" (float, LR used during that epoch).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model(dropout=0.5, in_dim=16, hidden=32, n_classes=4):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, n_classes),
    )


def train_step(model, opt, xb, yb):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(xb), yb)
    loss.backward()
    opt.step()
    return loss.detach().item()


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    for xb, yb in loader:
        pred = model(xb).argmax(dim=-1)
        correct += (pred == yb).sum().item()
        total += yb.numel()
    return correct / max(1, total)


def fit(model, loader, epochs, lr=0.1, gamma=0.5):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=gamma)
    history = []
    loss = float("nan")
    for epoch in range(epochs):
        current_lr = opt.param_groups[0]["lr"]
        for xb, yb in loader:
            loss = train_step(model, opt, xb, yb)
        history.append(
            {
                "epoch": epoch,
                "loss": loss,
                "val_acc": evaluate(model, loader),
                "lr": current_lr,
            }
        )
        sched.step()
    return history
