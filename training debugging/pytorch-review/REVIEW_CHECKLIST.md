# PyTorch review checklist

Read a PyTorch file in this order. The order matters: a wrong shape or a wrong
device is cheap to spot and explains half of the other symptoms, and the silent
bugs (loss scaling, eval mode) are only visible once the plumbing is sound.

For each line: **symptom** in the code -> what it costs.

## 1. Shapes and layout

- Declared layer dims match the tensors actually flowing: `nn.Linear(a, b)`
  followed by `nn.Linear(b, c)`. `hidden // 2` in the middle of a stack.
- `view` after `transpose`/`permute` (non-contiguous) -> `RuntimeError`, or a
  wrong layout if the memory happens to be contiguous. Use `reshape`, or
  `contiguous().view`.
- `(B, H, T, D) -> (B, T, H*D)`: `permute` then `reshape`, never `view`.
- Reductions that are later broadcast: `mean(dim=1)` without `keepdim=True`,
  then `x - mean` -> shape mismatch or silent misalignment.
- Mask of shape `(B, T)` multiplied into `(B, T, D)`: needs
  `unsqueeze(-1)`, not `unsqueeze(1)`.
- Broadcasting that "works": `(B, T, T) * (B, 1, T)` is legal, silently wrong.
- Slicing for windows: `len - seq_len` (not `//`, not `- seq_len + 1`),
  `tokens[i:i+n]` vs `tokens[i+1:i+1+n]`.

## 2. dtypes and device

- `float32` params with `float64` inputs -> `matmul` error; look for
  `torch.tensor(...)` without `dtype`, `.numpy()` without `.astype`.
- Integer tensors fed to `exp`, `log`, `softmax`; `torch.arange(n)` as a
  position id vs as a float.
- Half precision: fp16 in `softmax`/`exp`/`log` without `autocast`; prefer
  `bfloat16` on modern hardware.
- `loss.item()` returns a Python float - fine for logging, useless for
  `backward()`.
- Device: any tensor created in the loop (`torch.zeros`, `torch.arange`,
  `mask`) must go to the same device as the model. Cross-device comparisons
  (`cpu == cuda`) raise, so grep for `== yb` and check both sides.
- `non_blocking=True` only means something with `pin_memory=True`.

## 3. Autograd

- `.grad` on a non-leaf: `x = x / 255; x.requires_grad_(True)` gives a tensor
  whose `.grad` stays `None`. Assign `requires_grad_` on a leaf (`.detach()`).
- In-place on a leaf that requires grad: `x -= ...`, `x.relu_()`, `x.div_()` ->
  `RuntimeError`; in-place on a saved tensor -> version-counter error. Prefer
  the out-of-place form, or wrap in `torch.no_grad()`.
- `.detach()` too early: it silently disconnects the graph, no error, no
  learning. After `loss.backward()`, assert that every parameter has a
  non-zero `.grad` - the cheapest sanity check there is.
- `torch.no_grad()` in the wrong place kills the graph; `set_grad_enabled(True)`
  inside a `no_grad` block for a sub-part.
- `retain_graph=True` only when calling `backward()` twice on purpose (WGAN-GP,
  double backward, `autograd.grad` after `backward`).
- `loss.backward()` inside a loop without `zero_grad()` -> gradients add up.
- `register_hook`/`autograd.grad` for input gradients, `create_graph=True` if
  you differentiate the gradient.

## 4. Loss and numerical stability

- `softmax` then `cross_entropy` -> softmax twice (silent, wrong scale).
- `softmax` then `log` -> `-inf` on underflow; use `log_softmax` or
  `cross_entropy(logits, ...)`.
- `log(0)`, `x / y` with `y == 0`, `sqrt(0)`, `norm()` of a zero vector: every
  division needs `clamp_min(eps)`.
- Label smoothing: `(1 - eps) * nll + eps * mean_c(-log p_c)`; the KD form
  needs `* T**2`.
- Reduction mismatch: `reduction="sum"` accumulated over micro-batches but
  compared with a per-sample mean; `batchmean` vs `mean` in `kl_div`.
- `ignore_index` respected in both the numerator and the denominator
  (`F.cross_entropy(..., ignore_index=-100)` does it; hand-written code
  usually does not).
- Padding token counted as a target -> the loss is dominated by pad positions.
- Accuracy: denominator is the number of *valid* labels, not `len(targets)`.
- `argmax` vs `round` for binary; `sigmoid` + `BCEWithLogitsLoss` (never
  `sigmoid` then `BCELoss`).

## 5. Training loop

- `optimizer.zero_grad()` at every step (before `backward`), or the gradients
  accumulate.
- `model.train()` at the top of the epoch, `model.eval()` around validation,
  and back to `train()` after. Forgetting `eval()` means `Dropout` is active
  and `BatchNorm` updates its running stats **on the validation set**: your
  val metric is noisy and the model is contaminated. This is the single most
  common silent bug.
- `with torch.no_grad():` around validation and generation.
- Scheduler stepped once per epoch for `StepLR`/`CosineAnnealingLR`, once per
  batch for `OneCycleLR`/`LambdaLR` with a step-based schedule, and never
  before the first `optimizer.step()`.
- `scheduler.step()` on the right object (not `optimizer.step()` twice).
- Loss accumulated as a tensor with a graph (`total += loss`) -> memory grows
  with the number of steps; use `loss.detach().item()`.
- Averaging: sample-weighted, not the mean of batch means.
- Gradient clipping after `scaler.unscale_(optimizer)`, before `scaler.step`.
- `model.load_state_dict(...)` after constructing the optimizer - the optimizer
  holds references to the parameter objects.
- Early stopping / `best_acc` compared with the right metric and with a
  validation that is reproducible.

## 6. Data pipeline

- `Dataset.__len__` returns the number of examples, `__getitem__` never returns
  an empty tensor, the last window is reachable.
- Next-token shift: `x = tokens[:-1]`, `y = tokens[1:]`, same length.
- Collate: pad inputs with the pad id, **pad labels with `ignore_index`**.
- `collate_fn` must be a module-level function: a `lambda` or a closure cannot
  be pickled and breaks every `num_workers > 0` (on Windows/macOS, at the first
  batch, with a `PicklingError` nobody reads).
- The dataset holds picklable state (no file handles, no `self.lock`, no
  CUDA tensors).
- `shuffle=True` for training only; `drop_last=True` only when a ragged batch
  breaks the model (BatchNorm with a batch of 1).
- Reproducibility: `DataLoader(generator=...)` seeded, and `worker_init_fn` if
  the dataset augments with NumPy or `random`.
- `persistent_workers=True` when epochs are short; `prefetch_factor`.
- Normalisation constants must match the preprocessing the model was designed
  for (`[0, 1]` vs `[-1, 1]` vs ImageNet stats).

## 7. Attention specifics

- `1 / sqrt(d)` scaling: forgetting it changes the softmax temperature and the
  gradient magnitude.
- `softmax(dim=-1)` over the keys.
- Mask applied **before** the softmax, with `-inf` (or
  `torch.finfo(dtype).min`), never after; and never with `0` (which means "a
  weight of zero" only if you renormalise).
- Fully masked row -> `softmax` of all `-inf` = NaN. Either use
  `finfo.min` and zero the row afterwards, or `masked_fill` with a large
  negative and `nan_to_num`.
- Causal mask: `tril` (j <= i), not `triu`; and the padding mask must be
  combined with it, not replace it.
- Mask dtype: `bool` for `masked_fill`, float only for the additive form; a
  `bool` tensor multiplied into `float` scores silently casts to 0/1.
- Multi-head: `transpose` to `(B, H, T, D)` before the matmul, `reshape` (not
  `view`) back to `(B, T, H*D)`.

## 8. Performance and memory (mention, do not block)

- Teacher/target network forwards without `no_grad()`.
- Accumulating list of tensors instead of floats.
- `.item()` in the inner loop (a sync per call, not a correctness bug).
- Logging `loss` (a graph) in a list - the classic OOM after 2000 steps.
- Recreating the optimizer or the scheduler inside the epoch loop.
- `torch.save(model)` vs `state_dict()`.
- `num_workers=0`, no `pin_memory`, no `non_blocking`.
- Not calling `torch.backends.cudnn.benchmark = True` for fixed shapes.

## 9. Distributed (if present)

- `DistributedSampler` with `shuffle` and `set_epoch(epoch)`.
- `loss.backward()` on each rank before `optimizer.step()`; DDP averages the
  gradients itself.
- Gradient accumulation + DDP: `with model.no_sync():` on all but the last
  micro-batch.
- `find_unused_parameters=True` only when the graph really is conditional.
- `BatchNorm` vs `SyncBatchNorm` for small per-rank batches.
- Rank 0 only for logging, saving and downloading.

## How to phrase a finding

`file:line` - **what is wrong** - **what it costs** - **the fix** - severity.

> `train.py:57` - validation runs without `model.eval()`; `BatchNorm` keeps
> updating its running stats on the val set, so `val_acc` both leaks and is
> noisy. Wrap the loop in `model.eval()` + `torch.no_grad()` and restore
> `model.train()` after. Blocking.

Not: "line 57 looks wrong". And when you are not sure, say what experiment
would settle it ("if I log the norm of the gradient before and after clipping,
I expect it to be identical - that proves the clipping is a no-op").
