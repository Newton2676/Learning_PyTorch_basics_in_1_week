# PyTorch review training

Eight small, broken PyTorch files, a runner that tells you whether your fixes
are right, and a reference solution for each. The goal is not "learn PyTorch" -
it is to build the reflex of *reading* PyTorch code and finding the bug that
silently costs you a week of training: a wrong denominator, a lost `no_grad`, a
scaling factor, an in-place op, a mask applied too late.

CPU-only, no GPU needed, no pytest, one dependency (`torch>=2.0`).

```bash
cd pytorch-review
python check.py            # what is still broken in exercises/
python check.py ex03       # one exercise
python check.py --list     # every check, by name
```

## Layout

```text
pytorch-review/
  check.py                  # the test harness: 30 checks over 8 files
  exercises/                # your working copy - 8 broken files
    ex01_shapes.py          # layer dims, view vs reshape, keepdim
    ex02_numerics.py        # integer division, missing epsilon, wrong denominator
    ex03_autograd.py        # non-leaf .grad, in-place on a leaf, detach()
    ex04_loss.py            # softmax then log, label smoothing, sum vs mean
    ex05_train_loop.py      # zero_grad, eval mode, no_grad, scheduler, logging
    ex06_attention.py       # 1/sqrt(d), softmax dim, mask placement, causal mask
    ex07_dataloader.py      # next-token shift, padding target, pickling, shuffle
    ex08_grad_accum.py      # micro-batch weighting, leftover gradients
  solutions/                # same 8 files, fixed + solutions/NOTES.md
  mock_review/              # a realistic 180-line script + ANSWERS.md
  REVIEW_CHECKLIST.md       # the checklist to internalise
```

Every exercise file starts with a **spec** in its docstring: the contract the
code is supposed to satisfy. The bugs are in the implementation, not in the
spec. That is deliberate - in review you are given an intention and asked
whether the code honours it.

## How to use it

The mistake to avoid is running the code first and fixing whatever crashes.
Real review happens before execution.

**Phase 1 - review without running (10 min per file).**
Read the file top to bottom, spec in hand. Write down every suspicion, in your
own words, with the impact: "this will train on padding", "this loses the
factor of N", "this returns None". Do not edit yet.

**Phase 2 - fix and let the harness tell you (10 min per file).**

```bash
python check.py ex05
```

Each check name states the property, not the line: `fit steps the scheduler
once per epoch`, `pad_collate pads inputs with pad_id and labels with
ignore_index`. If you fix something and another check breaks, you learned
something about the coupling - that happens in real code too.

**Phase 3 - compare.**

```bash
diff exercises/ex05_train_loop.py solutions/ex05_train_loop.py
```

Then read the matching section of `solutions/NOTES.md`: the bug, why it is
subtle, and how to phrase it in a review. If your fix differs from mine but
passes the checks, your fix is fine - the harness is the contract, the
solution is one way to satisfy it.

**Phase 4 - the mock review.**
`mock_review/script.py` is a distillation training script, unannotated, that
you cannot run. Review it cold, 20 minutes, ranked findings, then open
`mock_review/ANSWERS.md`. This is the closest thing to the real exercise: the
interesting bugs there are not the ones that raise.

Suggested plan: 2 exercises per sitting, 40 minutes, then the mock. Two passes
over the whole set on two different days is worth more than one long session -
the second pass is where the reflexes stick.

## Rules of the game

- Never read `solutions/` before phase 3. A failing check tells you the
  property that is violated; that is usually enough.
- If a check fails for a reason you do not understand, run
  `python check.py exNN -v` for the traceback, then reproduce it in a
  three-line snippet. Learning to reduce a failure to three lines is half of
  debugging.
- Do not "fix" a file to make a check pass by special-casing the check's input
  (returning a constant, testing for shape `(2, 3, 5, 4)`). The checks use
  several sizes and several random seeds on purpose.
- Some files have 3 bugs, some 4. `solutions/NOTES.md` gives the count per
  file - after your own pass, not before.

## Deliberate themes

The eight files are chosen to cover what a PyTorch reviewer is actually asked
about: loss mathematics and numerical stability, autograd mechanics, the
train/eval mode distinction, attention masking, the data pipeline (including
the Windows `num_workers` pickling trap), gradient accumulation, and metrics
that are wrong in a way no exception reveals.

The most useful mental model: **every bug here either crashes immediately or
produces a model that trains anyway, just worse.** The second category is the
one being tested.
