# Solutions - what was broken, and how to say it

Read this after your own pass. Each entry gives the injected bugs, the check
that catches them, and the sentence you would write in a review. Fix counts:
ex01: 3, ex02: 3, ex03: 3, ex04: 3, ex05: 4, ex06: 3, ex07: 4, ex08: 2.

---

## ex01 - shapes (3 bugs)

**1. `nn.Linear(hidden, hidden // 2)` in the middle of the stack.**
`fc3` still expects `hidden` features. `RuntimeError: mat1 and mat2 shapes
cannot be multiplied (4x16 and 32x10)`. Cheap to find, but it teaches the
reflex: with a `hidden=32` default, trace the widths by hand before blaming the
data.

**2. `x.transpose(1, 2)` then `.view(b, t, h * d)`.**
A transpose does not move the data, it only changes the strides, so `view` -
which requires compatible strides - fails. `contiguous().view` or `reshape`.
The nastier variant: when the shape happens to be compatible, `view` succeeds
and **silently mixes the wrong elements**. This is why the check compares the
values against `permute(0, 2, 1, 3).reshape(...)` and not only the shape.

**3. `(x * mask).sum(1) / mask.sum(1)` without `keepdim=True`.**
`(B, D) / (B,)` broadcasts `(B,)` against the *last* dimension -> either a size
mismatch (`D != B`) or, when `B == D`, a wrong division that nobody notices.
Fix: `mask.sum(dim=1, keepdim=True).clamp_min(1)`. The `clamp_min` is the second
half of the bug: a fully padded sequence divides by zero and gives NaN.

Review sentence: "`masked_mean` divides by `mask.sum(1)` without `keepdim`, so
the broadcast is against the feature dimension; and an empty mask gives NaN.
`keepdim=True` plus `clamp_min(1)`."

---

## ex02 - numerics (3 bugs, none of them raises)

**1. `(step - warmup_steps) // span`.** Integer floor division: `progress` is
`0` for the whole run, so the cosine never decays - the LR stays flat at
`base_lr` after the warmup. Nothing in the logs says "wrong", you just train
with a 100x too large LR at the end. The tell: the schedule is a pure function
of `step`, so plotting it for 20 steps takes 10 seconds and shows a flat line.
Note that `//` gives exactly `1` at `step == total_steps`, which is why "the LR
does reach the floor" is not enough as a test.

**2. `(x - mean) / std` with no epsilon.**
A constant column has `std == 0` -> `nan` in the whole column, then `nan` in the
loss, then `nan` in every weight after the first step. Fix: `std.clamp_min(eps)`.
Reviewer's question: "what happens if a feature is constant in this batch?"

**3. `correct / targets.numel()`.**
The numerator excludes `ignore_index`, the denominator does not: with 30% of the
labels ignored, the reported accuracy is 70% of the truth - and every
comparison against `best_acc` is affected the same way, so it looks consistent.
Denominator must be `valid.sum()`.

Review sentence: "`accuracy` divides by `len(targets)` while masking out the
ignored labels: the metric is systematically low whenever padding is present."

---

## ex03 - autograd (3 bugs)

**1. `requires_grad_` on a tensor that is no longer a leaf.**
`xn = x.clone().requires_grad_(True)` makes `xn` a leaf; the next line
`xn = xn / scale` rebinds the name to a **non-leaf** tensor, and `.grad` is only
populated for leaves. `xn.grad` is `None`, and PyTorch only warns
("The .grad attribute of a Tensor that is not a leaf Tensor is being accessed")
if you are lucky. Fix: `(x / scale).detach().requires_grad_(True)` - normalise
first, then attach the graph. Watch for the variant where the student keeps the
leaf but forgets that the gradient is now w.r.t. the *rescaled* input, off by a
factor of `scale`.

**2. In-place subtraction on a leaf that requires grad.**
`xc -= xc.mean(...)` -> `RuntimeError: a leaf Variable that requires grad is
being used in an in-place operation`. The fix is one character
(`xc = xc - ...`). The reason is worth knowing: autograd needs the pre-op value
to compute the gradient, so it forbids mutating a leaf.

**3. `F.normalize(model(x)).detach()`.**
No exception at all: `detach()` cuts the graph, so `cross_entropy` still
returns a plausible loss and `backward()` raises only if nothing else requires
grad (`element 0 of tensors does not require grad`) - or, in a bigger model,
trains nothing at all because the branch is disconnected. The test that always
works: after `backward()`, every parameter must have a non-zero `.grad`.

Review sentence: "`normalized_ce` detaches the features, so the loss does not
reach the encoder - it will happily log a decreasing loss for a model that only
trains its head."

---

## ex04 - loss (3 bugs)

**1. `F.softmax(logits).log()` instead of `F.log_softmax(logits)`.**
`softmax` underflows to exactly 0 for logits more than ~90 apart in fp32, and
`log(0) = -inf`. It works fine at initialisation (small logits) and explodes
after a few epochs, which is the worst possible failure mode. `log_softmax`
computes `x - logsumexp(x)` and never materialises the probability.

**2. `nll + smoothing * smooth` instead of `(1 - smoothing) * nll + ...`.**
The target class keeps full weight *and* the uniform part is added, so the loss
is not a convex combination: with `smoothing=0.5` the target gets 3x the
intended weight. Silent, plausible-looking, and it changes what "alpha" means
in the training script.

**3. `.sum()` where the spec asks for the mean.**
The loss scales with the batch size, so the effective LR scales with the batch
size - and with `ignore_index` positions the scale also depends on how much
padding is in the batch. The tell: the reported loss jumps when you change
`batch_size`.

Review sentence: "the hand-written CE differs from `F.cross_entropy` in three
ways: log of an already-normalised probability, no `(1 - eps)` on the NLL term,
and a sum instead of a mean over valid positions. Just call
`F.cross_entropy(..., label_smoothing=...)`."

---

## ex05 - training loop (4 bugs)

**1. No `optimizer.zero_grad()` in `train_step`.**
Gradients add up across steps, so the update direction is the sum of past
gradients: training still "works" (the loss goes down), which is why this
survives so long. The check runs two identical steps with `lr=0` and compares
the gradients with one step: exactly 2x.

**2. `evaluate` without `model.eval()`.**
Dropout stays active, so the same model on the same loader gives a different
accuracy on every call - and `best_acc` becomes a lottery. The test calls it
five times. The fix is `model.eval()` plus `@torch.no_grad()`, and in a bigger
codebase, `model.train()` afterwards (forgetting that is bug #2 of
`mock_review/`).

**3. `history.append({"loss": loss})` with a live tensor.**
`train_step` returned the tensor instead of `loss.detach().item()`. Each entry
keeps the whole autograd graph alive - the classic "my 8 GB run OOMs at step
2000 for no reason". Two checks catch it: the history is not JSON-serialisable,
and nothing in the file is a float. Reviewers should ask "what exactly is in
`history`?" - the answer is "every activation of every step".

**4. `scheduler.step()` inside the batch loop.**
`StepLR(step_size=1)` counts *calls*, not epochs: with 4 batches per epoch and
`gamma=0.5`, the LR is divided by 16 per epoch and is at ~1e-6 after 8 epochs.
Nothing raises; the loss curve just flattens and everyone blames the data.
Either move it to the end of the epoch, or use `OneCycleLR`/`LambdaLR` which are
meant to be stepped per batch.

Review sentence: "`train_step` never zeroes the gradients, `evaluate` runs in
train mode, the history keeps graph tensors, and `StepLR` is stepped per batch
although it is an epoch scheduler."

---

## ex06 - attention (3 bugs)

**1. `causal_mask` uses `triu`.** Every query sees the future and not itself:
the model learns from the token it is supposed to predict. On a language model
the loss starts suspiciously low and then plateaus. The test compares against
`tril` element by element, and the failure message prints the mask, which makes
the diagnosis obvious - in real life you find it by asking "why is the loss
2.3 at step 0 instead of 6.9?".

**2. Missing `1 / sqrt(d)`.** The softmax temperature changes with the head
dimension: with `d=64` the logits are 8x too large, the attention is nearly
one-hot, and the gradients vanish. Silent, and it looks like "the model is very
confident". Fix: `(q @ k.transpose(-2, -1)) / math.sqrt(d)`.

**3. Mask applied after the softmax, and `softmax(dim=-2)`.**
`attn * mask` zeroes weights *without* renormalising, so the rows no longer sum
to 1 and the output magnitude shrinks with the amount of padding. And `dim=-2`
normalises over the *query* axis, which is meaningless - it still produces
finite numbers, so nothing complains. A mask must be applied to the scores,
before the softmax, with `-inf`.

Bonus: a fully masked row is the only case that yields NaN, which is why the
third check insists on zeros. State the policy in the docstring, because "NaN
is fine, that row is padding anyway" is a defensible position - until the NaN
propagates through `mean()` into the whole loss.

Review sentence: "no `1/sqrt(d)` scaling, softmax over the wrong axis, and the
mask multiplied after the softmax instead of `masked_fill(-inf)` before it: the
attention weights do not sum to one on padded rows."

---

## ex07 - data pipeline (4 bugs)

**1. `labels = sentence[:-1]`.** No shift: the model is trained to copy its
input. Loss drops to ~0 in one epoch, the model is useless, and the metric says
everything is great. This is the canonical "too good to be true" bug.

**2. `len() = len(sentences) - 1`.** The last example is silently dropped in
every epoch. Harmless for a benchmark, wrong for a small dataset, and invisible
unless you compare `len(dataset)` with `len(sentences)`.

**3. Labels padded with `pad_id` (0) instead of `ignore_index` (-100).**
The loss is computed on padding positions whose target is the token id 0: the
model learns to predict "pad" everywhere, and the effective loss is dominated
by padding on short sequences. The fix is in the collate function, and it is
the reason `ignore_index` exists.

**4. `collate_fn=lambda b: pad_collate(b)`.** A lambda cannot be pickled, so
`num_workers > 0` dies in the worker at the first batch
(`AttributeError: Can't pickle local object`), on Windows and macOS in
particular, because the default start method is `spawn`. Pass the module-level
function itself: `collate_fn=pad_collate`. A `functools.partial` of a top-level
function is also fine; a closure is not.

Review sentence: "the labels are not shifted, `__len__` drops the last sample,
padding is a valid target, and the lambda `collate_fn` breaks every
`num_workers > 0`."

---

## ex08 - gradient accumulation (2 bugs)

**1. Per-micro-batch means summed instead of weighted.**
`F.cross_entropy` returns the mean over the micro-batch; adding those means
gives `sum_i mean_i`, while the correct full-batch mean is
`sum_i (n_i / N) * mean_i`. With equal shards it is off by the number of
shards; with unequal shards (4, 4, 2 here) it is off by a different factor per
parameter - i.e. a wrong gradient direction, not just a wrong magnitude. Same
family as ex04's `sum` vs `mean`, one level up.

The two equivalent forms:
`(loss * n_i / N).backward()` with `reduction="mean"`, or
`F.cross_entropy(..., reduction="sum") / N`.

**2. No `zero_grad` at the start.**
The second call accumulates onto the first one's gradients: in a loop over
epochs, the gradients grow linearly with the number of epochs. The check calls
the function twice and compares with a single call.

Mention, not injected: `optimizer.zero_grad()` *inside* the micro-batch loop
(only the last shard counts), and with DDP, `model.no_sync()` on all but the
last micro-batch. And with AMP, call `scaler.unscale_(optimizer)` before
clipping, then `scaler.step(optimizer)`.

Review sentence: "the micro-batch losses are summed without the `n_i / N`
weighting, so with ragged shards the gradient is not the full-batch gradient;
and there is no `zero_grad` at the start, so repeated calls accumulate."

---

## What this set is training

| Reflex | Exercise |
| --- | --- |
| Read the contract, not the code | all (spec in docstring) |
| Trace shapes on paper | 01 |
| Suspect any `//`, any division, any denominator | 02, 04, 08 |
| Check `.grad` is not `None` | 03 |
| log/softmax/exp ordering | 04, 06 |
| `train()` / `eval()` / `no_grad()` | 05 |
| Mask before softmax | 06 |
| Trust nothing "too good to be true" | 04, 07 |
| Per-sample mean vs per-batch mean | 04, 05, 08 |
| Pickling constraints of `num_workers` | 07 |
| Rank findings by impact | `mock_review/` |
