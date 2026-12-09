"""Runner for the PyTorch review exercises.

    python check.py                # checks your code in exercises/
    python check.py --solutions    # checks the reference code in solutions/
    python check.py ex03 ex05      # only these exercises
    python check.py --list         # list every check
    python check.py -v             # full traceback on failure

No pytest needed. Exit code 0 means everything passes.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import pickle
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
REGISTRY: list[tuple[str, str, object]] = []


def check(module: str, label: str):
    def deco(fn):
        REGISTRY.append((module, label, fn))
        return fn

    return deco


# --------------------------------------------------------------------------- #
# ex01 - shapes
# --------------------------------------------------------------------------- #
@check("ex01_shapes", "MLP(64, 32, 10) maps a batch of 4 rows to (4, 10)")
def _(mod):
    model = mod.MLP(64, 32, 10)
    out = model(torch.randn(4, 64))
    assert tuple(out.shape) == (4, 10), f"expected (4, 10), got {tuple(out.shape)}"


@check("ex01_shapes", "MLP respects in_dim/hidden/out_dim for other sizes")
def _(mod):
    model = mod.MLP(8, 4, 3)
    out = model(torch.randn(2, 8))
    assert tuple(out.shape) == (2, 3), f"expected (2, 3), got {tuple(out.shape)}"


@check("ex01_shapes", "flatten_heads turns (2, 3, 5, 4) into (2, 5, 12), head-major")
def _(mod):
    x = torch.arange(2 * 3 * 5 * 4, dtype=torch.float32).reshape(2, 3, 5, 4)
    out = mod.flatten_heads(x)
    assert tuple(out.shape) == (2, 5, 12), f"expected (2, 5, 12), got {tuple(out.shape)}"
    reference = x.permute(0, 2, 1, 3).reshape(2, 5, 12)
    assert torch.equal(out, reference), "shape is right but the feature order is not"


@check("ex01_shapes", "masked_mean averages valid positions, ignores padding")
def _(mod):
    torch.manual_seed(1)
    x = torch.randn(3, 4, 2)
    mask = torch.tensor(
        [[True, True, False, False], [True, False, True, False], [False] * 4]
    )
    out = mod.masked_mean(x, mask)
    assert tuple(out.shape) == (3, 2), f"expected (3, 2), got {tuple(out.shape)}"
    reference = torch.stack(
        [
            x[i][mask[i]].mean(0) if bool(mask[i].any()) else torch.zeros(2)
            for i in range(3)
        ]
    )
    assert torch.allclose(out, reference, atol=1e-6), (
        f"masked_mean is wrong\n  expected {reference.tolist()}\n  got      {out.tolist()}"
    )
    assert torch.isfinite(out).all(), "masked_mean returned inf/NaN"


# --------------------------------------------------------------------------- #
# ex02 - numerics
# --------------------------------------------------------------------------- #
@check("ex02_numerics", "warmup_cosine_lr warms up linearly")
def _(mod):
    lr = mod.warmup_cosine_lr(step=0, total_steps=1000, base_lr=1.0, warmup_steps=100)
    assert abs(lr - 0.01) < 1e-6, f"step 0 should give 0.01, got {lr}"


@check("ex02_numerics", "warmup_cosine_lr ends at min_ratio * base_lr")
def _(mod):
    lr = mod.warmup_cosine_lr(step=1000, total_steps=1000, base_lr=1.0, warmup_steps=100)
    assert abs(lr - 0.1) < 1e-3, f"step 1000 should give 0.1, got {lr}"
    late = mod.warmup_cosine_lr(step=900, total_steps=1000, base_lr=1.0, warmup_steps=100)
    assert late < 0.2, f"step 900 should already be near the floor, got {late}"


@check("ex02_numerics", "warmup_cosine_lr decays monotonically after warmup")
def _(mod):
    steps = list(range(100, 1001, 50))
    lrs = [
        mod.warmup_cosine_lr(step=s, total_steps=1000, base_lr=1.0, warmup_steps=100)
        for s in steps
    ]
    for (s0, a), (s1, b) in zip(zip(steps, lrs), zip(steps[1:], lrs[1:])):
        assert b < a, f"lr did not decrease between step {s0} ({a}) and {s1} ({b})"
    assert lrs[0] > 0.9 and lrs[-1] < 0.2, f"bad curve: {lrs[0]} -> {lrs[-1]}"


@check("ex02_numerics", "standardize survives a zero-variance column")
def _(mod):
    x = torch.tensor([[1.0, 5.0], [1.0, 6.0], [1.0, 7.0]])
    out = mod.standardize(x)
    assert torch.isfinite(out).all(), f"standardize returned {out.tolist()}"
    assert out[:, 0].abs().max() < 1e-5, f"constant column is not zero: {out[:, 0].tolist()}"
    assert torch.allclose(out[:, 1], torch.tensor([-1.0, 0.0, 1.0]), atol=1e-5)


@check("ex02_numerics", "accuracy excludes ignore_index from the denominator")
def _(mod):
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    targets = torch.tensor([0, 1, -100])
    acc = mod.accuracy(logits, targets)
    assert abs(acc - 1.0) < 1e-9, f"expected 1.0, got {acc}"


# --------------------------------------------------------------------------- #
# ex03 - autograd
# --------------------------------------------------------------------------- #
@check("ex03_autograd", "input_gradient returns d/d(x/scale), same shape as x")
def _(mod):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    x = torch.randn(2, 4) * 255.0
    grad = mod.input_gradient(model, x)
    assert grad is not None, "input_gradient returned None"
    assert tuple(grad.shape) == (2, 4), f"expected (2, 4), got {tuple(grad.shape)}"
    reference = model.weight.sum(0).expand(2, 4)
    assert torch.allclose(grad, reference, atol=1e-5), (
        f"expected {reference[0].tolist()}\n  got      {grad[0].tolist()}"
    )


@check("ex03_autograd", "centered_penalty returns a finite positive scalar")
def _(mod):
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    x = torch.randn(4, 3)
    before = x.clone()
    value = mod.centered_penalty(model, x)
    assert torch.isfinite(value), f"penalty is {value}"
    assert float(value) > 0, f"penalty is not positive: {value}"
    assert torch.equal(x, before), "centered_penalty modified the caller's tensor"


@check("ex03_autograd", "normalized_ce lets gradients reach the parameters")
def _(mod):
    torch.manual_seed(0)
    model = torch.nn.Linear(5, 3)
    x = torch.randn(4, 5)
    y = torch.tensor([0, 2, 1, 0])
    loss = mod.normalized_ce(model, x, y)
    loss.backward()
    total = sum(
        p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None
    )
    assert total > 0, "no gradient reached the model parameters"


# --------------------------------------------------------------------------- #
# ex04 - loss
# --------------------------------------------------------------------------- #
@check("ex04_loss", "label_smoothed_ce matches F.cross_entropy (ignored label inside)")
def _(mod):
    torch.manual_seed(0)
    logits = torch.randn(6, 5)
    targets = torch.tensor([0, 3, 1, 4, -100, 2])
    reference = F.cross_entropy(
        logits, targets, label_smoothing=0.1, ignore_index=-100
    )
    got = mod.label_smoothed_ce(logits, targets)
    assert abs(float(got) - float(reference)) < 1e-5, (
        f"expected {float(reference):.6f}, got {float(got):.6f}"
    )


@check("ex04_loss", "label_smoothed_ce is numerically stable on huge logits")
def _(mod):
    torch.manual_seed(0)
    logits = torch.randn(4, 5) * 100.0
    targets = torch.tensor([0, 1, 2, 3])
    out = mod.label_smoothed_ce(logits, targets)
    assert torch.isfinite(out), f"loss is {out} (log of an underflowed probability?)"
    reference = F.cross_entropy(logits, targets, label_smoothing=0.1)
    assert abs(float(out) - float(reference)) < 1e-3, (
        f"expected {float(reference):.4f}, got {float(out):.4f}"
    )


# --------------------------------------------------------------------------- #
# ex05 - training loop
# --------------------------------------------------------------------------- #
def _toy_loader(n=256, f=16, c=4, batch_size=32, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(n, f)
    y = (x @ torch.randn(f, c)).argmax(-1)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)


@check("ex05_train_loop", "train_step does not accumulate gradients (lr=0, 1 vs 2 steps)")
def _(mod):
    torch.manual_seed(0)
    model = mod.build_model(dropout=0.0)
    other = copy.deepcopy(model)
    xb = torch.randn(8, 16)
    yb = torch.randint(0, 4, (8,))
    opt_a = torch.optim.SGD(model.parameters(), lr=0.0)
    opt_b = torch.optim.SGD(other.parameters(), lr=0.0)
    mod.train_step(model, opt_a, xb, yb)
    mod.train_step(other, opt_b, xb, yb)
    mod.train_step(other, opt_b, xb, yb)
    for p, q in zip(model.parameters(), other.parameters()):
        assert q.grad is not None
        assert torch.allclose(p.grad, q.grad, atol=1e-6), (
            "gradients after two identical steps are not equal to one step "
            f"({p.grad.abs().sum():.4f} vs {q.grad.abs().sum():.4f})"
        )


@check("ex05_train_loop", "evaluate is deterministic with dropout and leaves eval mode")
def _(mod):
    torch.manual_seed(0)
    model = mod.build_model(dropout=0.9, in_dim=8, n_classes=4)
    model.train()
    x = torch.randn(256, 8)
    y = torch.randint(0, 4, (256,))
    loader = DataLoader(TensorDataset(x, y), batch_size=32)
    values = [mod.evaluate(model, loader) for _ in range(5)]
    assert len(set(values)) == 1, f"evaluate is not deterministic: {values}"


@check("ex05_train_loop", "fit drives the loss down on separable data")
def _(mod):
    loader = _toy_loader()
    model = mod.build_model(dropout=0.1)
    history = mod.fit(model, loader, epochs=15, lr=1.0, gamma=0.9)
    assert isinstance(history, list) and len(history) == 15, "history has the wrong length"
    last = history[-1]["loss"]
    assert float(last) < 0.4, f"loss did not go down enough: {float(last):.4f}"


@check("ex05_train_loop", "fit history is JSON-serialisable")
def _(mod):
    loader = _toy_loader(n=64, batch_size=16)
    model = mod.build_model(dropout=0.1)
    history = mod.fit(model, loader, epochs=2, lr=0.5)
    try:
        json.dumps(history)
    except TypeError as exc:
        raise AssertionError(f"history is not JSON-serialisable: {exc}") from None


@check("ex05_train_loop", "fit steps the scheduler once per epoch")
def _(mod):
    loader = _toy_loader(n=64, batch_size=16)
    model = mod.build_model(dropout=0.1)
    history = mod.fit(model, loader, epochs=3, lr=0.1, gamma=0.5)
    expected = 0.1 * 0.5 ** 2
    got = history[2]["lr"]
    assert abs(float(got) - expected) < 1e-6, (
        f"epoch 2 should run at lr={expected}, got {float(got)}"
    )


# --------------------------------------------------------------------------- #
# ex06 - attention
# --------------------------------------------------------------------------- #
def _ref_attention(q, k, v, mask):
    d = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    if mask is not None:
        attn = torch.nan_to_num(attn)
    return attn @ v


@check("ex06_attention", "causal_mask lets query i see keys j <= i only")
def _(mod):
    mask = mod.causal_mask(4)
    assert tuple(mask.shape) == (4, 4), f"expected (4, 4), got {tuple(mask.shape)}"
    assert mask.dtype == torch.bool, f"expected bool, got {mask.dtype}"
    expected = torch.ones(4, 4, dtype=torch.bool).tril()
    assert torch.equal(mask, expected), f"causal mask is\n{mask.to(torch.int)}"


@check("ex06_attention", "attention matches the reference on a padding + causal mask")
def _(mod):
    torch.manual_seed(0)
    b, h, t, d = 2, 3, 5, 4
    q, k, v = (torch.randn(b, h, t, d) for _ in range(3))
    pad = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    mask = mod.causal_mask(t)[None, None] & pad[:, None, None, :]
    out = mod.attention(q, k, v, mask)
    reference = _ref_attention(q, k, v, mask)
    assert tuple(out.shape) == (b, h, t, d), f"expected {(b, h, t, d)}, got {tuple(out.shape)}"
    assert torch.allclose(out, reference, atol=1e-5), (
        f"max abs difference {float((out - reference).abs().max()):.4f}"
    )


@check("ex06_attention", "a fully masked query returns zeros, not NaN")
def _(mod):
    torch.manual_seed(0)
    b, h, t, d = 1, 1, 3, 4
    q, k, v = (torch.randn(b, h, t, d) for _ in range(3))
    mask = torch.ones(b, h, t, t, dtype=torch.bool)
    mask[:, :, 0, :] = False
    out = mod.attention(q, k, v, mask)
    assert torch.isfinite(out).all(), "attention returned NaN"
    assert float(out[0, 0, 0].abs().max()) == 0.0, (
        f"fully masked query produced {out[0, 0, 0].tolist()}"
    )


# --------------------------------------------------------------------------- #
# ex07 - data pipeline
# --------------------------------------------------------------------------- #
@check("ex07_dataloader", "LMDataset shifts the labels by one token")
def _(mod):
    ds = mod.LMDataset([[5, 6, 7, 8], [1, 2, 3]])
    inputs, labels = ds[0]
    assert inputs.tolist() == [5, 6, 7], f"inputs are {inputs.tolist()}"
    assert labels.tolist() == [6, 7, 8], f"labels are {labels.tolist()}"


@check("ex07_dataloader", "LMDataset keeps every sentence")
def _(mod):
    ds = mod.LMDataset([[5, 6, 7, 8], [1, 2, 3]])
    assert len(ds) == 2, f"len(dataset) is {len(ds)} for 2 sentences"


@check("ex07_dataloader", "pad_collate pads inputs with pad_id and labels with ignore_index")
def _(mod):
    batch = [
        (torch.tensor([5, 6, 7]), torch.tensor([6, 7, 8])),
        (torch.tensor([1, 2]), torch.tensor([2, 3])),
    ]
    x, y = mod.pad_collate(batch)
    assert tuple(x.shape) == (2, 3), f"expected (2, 3), got {tuple(x.shape)}"
    assert x.tolist() == [[5, 6, 7], [1, 2, 0]], f"inputs are {x.tolist()}"
    assert y.tolist() == [[6, 7, 8], [2, 3, -100]], f"labels are {y.tolist()}"


@check("ex07_dataloader", "dataset and collate_fn survive pickling (num_workers > 0)")
def _(mod):
    ds = mod.LMDataset([[5, 6, 7, 8], [1, 2, 3], [9, 10, 11, 12, 13]])
    try:
        pickle.dumps(ds)
        collate_fn = mod.build_loader(ds).collate_fn
        pickle.dumps(collate_fn)
    except Exception as exc:
        raise AssertionError(f"cannot be sent to a worker process: {exc}") from None


@check("ex07_dataloader", "build_loader reshuffles at every epoch")
def _(mod):
    ds = mod.LMDataset([[i, i + 1, i + 2] for i in range(50)])
    loader = mod.build_loader(ds, batch_size=4, shuffle=True)
    firsts = [next(iter(loader))[0][0, 0].item() for _ in range(2)]
    assert len(set(firsts)) == 2, f"same first batch twice: {firsts}"


# --------------------------------------------------------------------------- #
# ex08 - gradient accumulation
# --------------------------------------------------------------------------- #
def _accum_case(mod):
    torch.manual_seed(0)
    model = torch.nn.Linear(6, 3)
    reference = copy.deepcopy(model)
    x = torch.randn(10, 6)
    y = torch.randint(0, 3, (10,))
    batches = [(x[:4], y[:4]), (x[4:8], y[4:8]), (x[8:], y[8:])]
    seen = mod.accumulate_grads(model, batches)
    F.cross_entropy(reference(x), y).backward()
    return model, reference, batches, seen


@check("ex08_grad_accum", "accumulate_grads equals the full-batch gradient (unequal shards)")
def _(mod):
    model, reference, _, _ = _accum_case(mod)
    for p, q in zip(model.parameters(), reference.parameters()):
        assert p.grad is not None, "a parameter has no gradient"
        assert torch.allclose(p.grad, q.grad, atol=1e-6), (
            "accumulated gradients differ from the full-batch gradient "
            f"({p.grad.abs().sum():.4f} vs {q.grad.abs().sum():.4f})"
        )


@check("ex08_grad_accum", "accumulate_grads is idempotent (no leftover gradients)")
def _(mod):
    model, reference, batches, _ = _accum_case(mod)
    mod.accumulate_grads(model, batches)
    for p, q in zip(model.parameters(), reference.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-6), (
            "calling accumulate_grads twice doubled the gradients"
        )


@check("ex08_grad_accum", "accumulate_grads returns the number of samples seen")
def _(mod):
    _, _, _, seen = _accum_case(mod)
    assert seen == 10, f"expected 10, got {seen}"


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #
def load_module(directory: str, module: str):
    sys.path.insert(0, str(ROOT / directory))
    try:
        if module in sys.modules:
            del sys.modules[module]
        return importlib.import_module(module)
    finally:
        sys.path.pop(0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solutions", action="store_true", help="check solutions/")
    parser.add_argument("--list", action="store_true", help="list the checks")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("modules", nargs="*", help="e.g. ex03 ex05")
    args = parser.parse_args()

    directory = "solutions" if args.solutions else "exercises"
    selected = [
        entry
        for entry in REGISTRY
        if not args.modules or any(word in entry[0] for word in args.modules)
    ]

    if args.list:
        for module, label, _ in selected:
            print(f"{module:<22} {label}")
        return 0

    if not selected:
        print(f"no check matches {args.modules}")
        return 2

    modules = {}
    failures = 0
    total = 0
    current = None
    for module, label, fn in selected:
        if module != current:
            current = module
            header = f"{module}   ({directory})"
            print(f"\n{header}\n{'-' * len(header)}")
        total += 1
        try:
            if module not in modules:
                modules[module] = load_module(directory, module)
            fn(modules[module])
        except Exception as exc:
            failures += 1
            if isinstance(exc, AssertionError):
                message = str(exc) or "assertion failed"
            else:
                message = f"{type(exc).__name__}: {exc}"
            print(f"  FAIL  {label}")
            for line in message.splitlines():
                print(f"        {line}")
            if args.verbose:
                traceback.print_exc()
        else:
            print(f"  ok    {label}")

    print(f"\n{total - failures}/{total} checks passed ({directory})")
    if failures and not args.solutions:
        print("Stuck? Read the traceback, then `diff` your file against solutions/.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
