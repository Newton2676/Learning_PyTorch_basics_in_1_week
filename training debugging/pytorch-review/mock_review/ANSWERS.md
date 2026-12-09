# Mock review - answers

Open this **only after** you have written down your own findings on
`mock_review/script.py`. In the real exercise nobody runs the code: you read it
and say out loud what is wrong, what you would block the PR for, and what is
just a nit.

A good answer separates three things:

- **blocking** - the training silently produces a wrong model, or the run will
  OOM / crash on a real cluster;
- **should fix** - it works, but it is a trap for the next person;
- **nit** - style, naming, micro-performance.

## Blocking

**1. The teacher forward runs inside the autograd graph.**
`teacher_logits = teacher(xb)` is called in the training loop with no
`torch.no_grad()` and no `.detach()`. The teacher's parameters have
`requires_grad=True` (they are plain `nn.Parameter`s of a plain module), so the
forward builds a graph for the teacher too: every teacher activation is kept
alive until `backward()`, and `backward()` also fills `teacher.grad` for nothing.
On a real model that is a large, silent memory increase (often the difference
between batch 64 fitting and not fitting). Fix: wrap the teacher call in
`with torch.no_grad():`, or call `teacher.requires_grad_(False)` once after
loading the checkpoint.

**2. Validation runs with the model in training mode.**
The validation loop inside `train()` never calls `student.eval()`, and the
`@torch.no_grad()` / `model.eval()` that would have done it live in
`evaluate()` - which is dead code, never called. Consequences:

- `BatchNorm1d` keeps updating its running statistics on the **validation**
  data. That is train/val contamination, and it changes the model's behaviour at
  test time;
- `Dropout` stays active, so `val_acc` is noisy from epoch to epoch. Comparing
  two epochs by `val_acc` - which is exactly what `best_acc` does - becomes a
  coin flip;
- gradients are tracked during validation for no reason (slower, more memory).

Fix: call `evaluate(student, val_loader)` - it already does `.eval()` and
`no_grad()` - and return `student.train()` afterwards (or rely on the
`student.train()` at the top of the next epoch, and be explicit about it).

**3. Gradient clipping happens on the scaled (AMP) gradients.**
With `--fp16`, `scaler.scale(loss).backward()` multiplies the gradients by a
large loss-scale factor. `clip_grad_norm_(..., args.clip)` is then applied to
those inflated gradients, so the 1.0 norm threshold is never reached and
clipping is a silent no-op - the exact instability it was supposed to prevent.
Fix: `scaler.unscale_(optimizer)` before `clip_grad_norm_`, then
`scaler.step(optimizer)`.

## Should fix

**4. The distillation term loses a factor of T.**
`kd = F.kl_div(...) * temperature` - the standard form is `* temperature ** 2`:
the `1/T` inside the softmax shrinks the gradient by `T**2`, and you multiply by
`T**2` to compensate. Missing one `T` means the KD term is under-weighted by a
factor `T` (2x here) relative to the cross entropy, silently changing the
`alpha` the author thinks they are using.

**5. Validation duplicates the metric and ignores the existing helper.**
The loop re-implements `evaluate()` (already in the file, unused), is not
wrapped in `no_grad()`, and accumulates on device tensors one `.sum().item()`
at a time. Pick one implementation; dead code in a training script rots fast.

**6. `best.pt` stores the whole module.**
`torch.save(student, ...)` pickles the class definition: loading it later
requires the exact same source layout, and it silently bakes in a
train-mode/device state. Save `student.state_dict()` and rebuild the module at
load time. Same for the "save the model that was in train mode" detail - call
`student.eval()` before saving if you keep the eager form.

## Nits

- `val_loader` is built with `shuffle=True`: it makes the validation metric
  non-reproducible for no benefit.
- `running.append(loss.item())` then `sum(running) / len(running)` averages
  batch losses, not samples: the last, short batch is over-weighted. Use
  `reduction="sum"` and divide by the number of samples seen.
- `optimizer.zero_grad()` without `set_to_none=True` keeps the `.grad` buffers
  allocated and costs a kernel per step.
- `device = torch.device("cuda")` is hardcoded: no CPU/MPS fallback, no
  `--device` flag, and it fails on a machine without CUDA.
- `DataLoader` with `num_workers=0` (the default) leaves the GPU idle while the
  batch is assembled; `pin_memory=True` + `non_blocking=True` is the usual pair
  for a GPU run.

## Decoys - these are correct, do not "fix" them

- The parameter-group split in `build_optimizer`: the first group inherits the
  `weight_decay=weight_decay` default, the second overrides it to `0.0`.
  Correct (no decay on biases and norm scales).
- `scheduler.step()` **inside** the batch loop: `OneCycleLR` is a per-step
  scheduler and `total_steps = len(train_loader) * args.epochs` matches.
  Stepping it per epoch would be the bug.
- `F.kl_div(..., log_target=True)` on two `log_softmax` tensors: correct pairing.
- `scaler.scale(...).backward()` -> `scaler.step(optimizer)` -> `scaler.update()`:
  correct order (only the clipping in between is misplaced).
- `optimizer.zero_grad()` **after** `scaler.step()`: correct - it clears the
  gradients that were just used, before the next `backward()`.

## How to say it in an interview

Lead with the impact, not the line: "this will silently train a worse model,
because validation pollutes the BatchNorm statistics". Then the fix in one
sentence. Then rank. An interviewer is checking whether you can distinguish
*this breaks the run* from *this is a matter of taste* - and whether you would
block a PR for a real reason.
