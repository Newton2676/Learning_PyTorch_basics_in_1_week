<div align="center">

# Learning PyTorch Basics in 1 Week

**From zero to coding a GPT from scratch a focused, deliberate week of PyTorch.**

Character-level language models, transformers built line by line, an
interview-grade revision drill, and a bug hunt to train your debugging
instincts.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## Why this repo exists

Most "learn PyTorch" paths either drown you in toy tensor operations or jump
straight to fine-tuning someone else's model. This week-long program does the
opposite: it builds a **GPT from scratch**, by hand, until every line of a
transformer is something you can write *and* explain out loud.

It was built as deliberate preparation for a **PyTorch coding interview**
(the bar: be able to code and explain a character-level GPT live, at the
whiteboard or in a shared editor). Everything here is the actual material I
used, organized so someone else can run the same week.

The end goal is not "I watched tutorials". It is:

> *"Give me an empty file, and I will write a bigram model, an MLP with
> context, one self-attention head, and a full GPT and tell you exactly
> what every tensor shape means."*

Writing from scratch proves you can build; the **bug hunt** in
`Training Debugging/` proves you can read and debug code you did not write:
find the silent bugs, narrate the triage out loud, symptom → cause → fix.
Both faces of the same interview.

## The 7-day roadmap

| Day | Focus | Level required |
|-----|-------|----------------|
| **1** | Karpathy's *Let's build GPT* (part 1): data, char tokenizer, batching, the **bigram model** → `bigram.py` | code from scratch |
| **2** | Karpathy's *Let's build GPT* (part 2): the self-attention math trick, causal `Head`, `MultiHeadAttention`, `FeedForward`, `Block`, full **GPT** → `gpt_dev.ipynb`, `gpt.py` | code from scratch |
| **3** | [learnpytorch.io](https://www.learnpytorch.io/) **00** (tensors, autograd) + **01** (the PyTorch workflow) | code from scratch |
| **4** | learnpytorch.io **02** (neural network classification, CNNs) | code from scratch |
| **5** | learnpytorch.io **03** (transfer learning) *know it, concepts over from-scratch* + **04** (custom datasets) *be able to read and explain the code* | read & explain |
| **6** | `revision_from_scratch.py`: the 8-section revision drill + the interview-ready GPT (pre-norm, vectorized multi-head) | the drill |
| **7** | The **bug hunts** in `Training Debugging/` + the `pytorch-review` program + `bigram_visual.py` visuals + **mock interview**: explain every block out loud, rewrite the bigram and the GPT in an empty file | interview rehearsal |

## Repository structure

```text
.
├── README.md                  # you are here
├── bigram.py                  # Day 1  the minimum viable language model
├── gpt_dev.ipynb              # Day 2  the video's companion notebook, followed end to end
├── gpt.py                     # Day 2  the finished GPT (~10.6M params)
├── revision_from_scratch.py   # Day 6  the 8-section drill + the interview GPT (self-contained)
├── bigram_visual.py           # Day 7  see every tensor, step by step (10 images)
└── Training Debugging/
    ├── bug_hunt.py            # Day 7  find the 6 bugs (some crash, some are silent)
    ├── gpt_bugs.py            # Day 7  a full GPT that runs but does not train as it should
    ├── gpt-debug-5-bugs-cachés-3-silencieux-2-crashs.py  # Day 7  5 injected bugs: 3 silent, 2 crashes
    ├── input.txt              # tiny Shakespeare: the hunts are self-contained
    ├── SOLUTIONS.md           # only after the hunt, or after 15 min stuck
    └── pytorch-review/       # the review program: 8 broken files + harness + mock review
```

## The files

### `bigram.py`  the minimum viable model
The smallest possible language model: a single `nn.Embedding(vocab_size, vocab_size)`.
Row *i* holds the logits for the token that follows token *i*. No context at all.
It teaches the entire skeleton every later model reuses: `forward` →
`cross_entropy` → `generate` (sample, append, repeat) → the training loop.
Expected: loss starts at ≈ 4.17 (= `-ln(1/65)`, random guess) and ends around 2.5.

### `gpt_dev.ipynb`  the full video walkthrough
The companion Jupyter notebook of the video, followed end to end:
tokenization, batching with `x`/`y` shifted by one token, the bigram, the
"mathematical trick" (weighted aggregation via a triangular matrix), v1 → v4
of self-attention, a hand-rolled `LayerNorm`, up to the full model. Run it
cell by cell in Jupyter or Colab (`wget` of the dataset included): it is the
guided tour the two standalone scripts summarize.

### `gpt.py`  the finished GPT
The complete decoder-only transformer: token + position embeddings, `Head`,
`MultiHeadAttention`, `FeedForward`, `Block` (attention + MLP with LayerNorm
and residuals), final LayerNorm, LM head, and the autoregressive `generate`
loop that crops the context to the last `block_size` tokens. ~10.6M parameters;
val loss ≈ 1.5 on tiny Shakespeare after 5000 iterations on a modern GPU.

### `revision_from_scratch.py`  the drill (the most important file)
A single self-contained script that reads like a tutorial and revises like a
test. It runs the whole journey end to end (bigram → MLP → trick → GPT) on CPU,
downloads the dataset if missing, and embeds the interview protocol:

1. Read a section, code it with comments.
2. **Close the file.**
3. Rewrite the section from memory in an empty file.
4. Diff, note every gap: that is your precise revision list.
5. Explain every line **out loud, in English**, as in a code review.

| Section | Topic | Target depth |
|---------|-------|--------------|
| 1 | Tokenizer + `get_batch` (targets shifted by one token) | from scratch |
| 2 | Bigram model + loop + generation *the vital minimum* | from scratch |
| 3 | MLP with context (Bengio 2003) *the real milestone, the bridge to GPT* | from scratch |
| 4 | The mathematical trick (weighted aggregation) | explain perfectly **and** from scratch |
| 5 | Causal `Head` (Q, K, V, scaling, masking) | explain with eyes closed, rewrite = bonus |
| 6 | `MultiHeadAttention` + `FeedForward` + `Block` | read + explain |
| 7 | Full GPT | read + explain |
| 8 | Canonical training loop with `estimate_loss` | read + explain |

Plus an annex of **debug reflexes** (shape mismatches, device mismatches,
NaN losses, the overfit-one-batch test, forgotten `model.eval()`,
double-softmax)  re-read it the day before the interview.

And at the very end of the file, the **interview version of the GPT**,
written to the standard of a coding round, focused on the two points an
interviewer will almost always probe: **pre-norm** residual blocks
(`x = x + attn(ln(x))`, and why the residual stays pure) and a
**vectorized multi-head attention** (one fused `C → 3C` projection, the
`(B, T, C) → (B, nh, T, hs)` folding, all heads in one batched
computation, `contiguous()` before `view`). Karpathy's last 5% (dropout,
custom init) is deliberately left out as read-only material. Expected:
val loss ~2.0-2.2, clearly below the bigram's 2.5 ceiling. And the same
skeleton is then repeated in a **NoComments region**: the bare version is
the test, the commented one the lesson.

### `bigram_visual.py`  for those who understand with their eyes
One image per step, ten steps, saved to a `bigram_viz/` folder  read them **in
order**: the vocabulary (`stoi`/`itos`), the text as one long tensor of
integers, one `x`/`y` window shifted by a token, the embedding table at init
(the whole model is *this* table), the forward pass to `(B, T, C)` logits, the
`view(B*T, C)` reshape for the loss, softmax + cross-entropy at one position
(the `-ln(1/65) ≈ 4.18` sanity check), the loss curve falling from ~4.2 to
~2.5, sampling with `multinomial` in `generate`, and the same table *after*
training. Because "each integer picks a row of the table" clicks a lot
faster as a picture. Bilingual (EN/FR) explanations in the console.

### `Training Debugging/`  the bug hunt (reasoning, not reciting)
Three debugging exercises in rising difficulty, formatted like real work
briefs. The rules are the same as in an interview: PyTorch docs allowed,
no LLM, narrate your triage out loud in English, and note the **symptom,
the cause, the fix** for every bug you catch.

1. **`bug_hunt.py` (warm-up).** *"This script should train a small 2-class
classifier and reach >90% val accuracy in 200 epochs. It doesn't. Find
and fix ALL the problems."* Six bugs hide in ~60 lines: some crash
loudly, the worst are **silent**, and one hides in the data itself.
`SOLUTIONS.md` opens only after the hunt (or after 15 minutes stuck), with
the ready-to-say English sentence for each bug.
2. **`gpt_bugs.py` (level 2).** A full character-level GPT that runs... but
does not train the way it should. Every deviation from the clean version
you wrote on Day 6 is a bug. Nothing crashes: the numbers are simply wrong.
3. **`gpt-debug-5-bugs-cachés-3-silencieux-2-crashs.py` (final boss).**
Exactly 5 injected bugs: 3 **silent** (the code runs but lies), 2
**crashes**. The mission, in order: run and observe each symptom BEFORE
hunting (when? where? which number?), form a hypothesis, localize the
line, fix, rerun, verify. Bonus: this version uses the fused-QKV multi-head
formulation: the same interview flavor you met at the end of
`revision_from_scratch.py`.

The folder is self-contained (`input.txt` included): run the hunts from
inside it.

#### `Training Debugging/pytorch-review/`  the review program (read code like a reviewer)
A self-contained review gym, CPU-only, one dependency (`torch>=2.0`):

- **`exercises/`** — 8 small *broken* PyTorch files, each with a spec in its
  docstring (the contract is right, the implementation is not): shapes/layout,
  numerics, autograd, loss math, the train loop, attention masking, the
  dataloader, gradient accumulation. Every bug either crashes immediately or,
  worse, trains anyway just worse.
- **`check.py`** — the harness: 30 checks over the 8 files. `python check.py`
  shows what is still broken, `check.py ex03` one file, `--list` every check.
- **`solutions/`** — the same 8 files fixed, plus `NOTES.md`: for each bug,
  why it is subtle and how to phrase it in a review.
- **`mock_review/`** — a realistic unannotated ~180-line training script to
  review cold in 20 minutes, with `ANSWERS.md` behind it.
- **`REVIEW_CHECKLIST.md`** — the reading order to internalize: shapes,
  dtypes/device, autograd, loss, train loop, attention, data.

The method, in 4 phases: (1) review **without running** for 10 min per
file, spec in hand, write down every suspicion; (2) fix, let the harness
judge; (3) `diff` against `solutions/`, read `NOTES.md`; (4) the mock
review. Two passes over the whole set on two different days beat one long
session. Full rules (never open `solutions/` before phase 3, no
special-casing the checks) in the folder's own README.

## Quickstart

```bash
pip install torch matplotlib  # matplotlib is only needed for bigram_visual.py

# tiny Shakespeare dataset (auto-downloaded by revision_from_scratch.py;
# bigram.py and gpt.py expect it in the working directory)
wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

python bigram.py                 # Day 1: a model that barely speaks English
python gpt.py                    # Day 2: ~10.6M params that speak Shakespeare
python revision_from_scratch.py  # Day 6: the full journey, CPU-friendly
python bigram_visual.py          # Day 7: 10 images in bigram_viz/, read them in order

cd "Training Debugging"           # the bug hunts are self-contained (input.txt inside)
python bug_hunt.py                # level 1: the classifier brief, 6 bugs
python gpt_bugs.py                # level 2: the GPT that trains wrong
python "gpt-debug-5-bugs-cachés-3-silencieux-2-crashs.py"  # level 3: 3 silent, 2 crashes

cd "Training Debugging/pytorch-review"
python check.py               # the review program: what is still broken
python check.py ex05          # one exercise only
```
## The "I know" checklist

The bar to clear by the end of the week  without looking anything up:

- [ ] Why `y` is `x` shifted by exactly one token
- [ ] Bigram model + training loop + `generate`, from memory, in an empty file
- [ ] Why the bigram loss starts at `-ln(1/vocab_size)` and what "better than 2.5" means
- [ ] How an MLP with context beats a bigram (and why it still isn't enough)
- [ ] The mathematical trick: loops → triangular matmul → masked softmax
- [ ] One self-attention head: what Q, K, V are, why `1/sqrt(head_size)`, why the causal mask
- [ ] Multi-head, FeedForward, LayerNorm, residuals: what each one contributes
- [ ] The full GPT forward pass, with shapes, at the whiteboard
- [ ] Pre-norm vs post-norm: why `x = x + attn(LN(x))` and not `LN(x + attn(x))`
- [ ] The vectorized multi-head: one fused `C → 3C` projection, the `(B, T, C) → (B, nh, T, hs)` folding, `contiguous()` before `view`
- [ ] The canonical training loop with `estimate_loss`, `no_grad`, `model.eval()`
- [ ] Every bug of the three hunts: which crash, which are silent, symptom → cause → fix for each

## Resources

- [Let's build GPT  Andrej Karpathy (video)](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [ng-video-lecture  the official companion notebook](https://github.com/karpathy/ng-video-lecture)
- [learnpytorch.io  Daniel Bourke, courses 00 to 04](https://www.learnpytorch.io/)
- [nanoGPT  the production-scale follow-up](https://github.com/karpathy/nanoGPT)
- [Attention Is All You Need  the transformer paper](https://arxiv.org/abs/1706.03762)
- [A Neural Probabilistic Language Model  Bengio et al., 2003](https://www.jmlr.org/papers/v3/bengio03a.html)

## Credits

The bigram/GPT code and the `gpt_dev.ipynb` notebook follow Andrej Karpathy's
[ng-video-lecture](https://github.com/karpathy/ng-video-lecture) (MIT license),
and the curriculum borrows from his [Zero to Hero](https://karpathy.ai/zero-to-hero.html)
series and [learnpytorch.io](https://www.learnpytorch.io/). `revision_from_scratch.py`
and `bigram_visual.py` are my own additions on top of that material.

Built in one focused week  and shared so the next person can do the same.

<div align="center">

**If this helped you, a ⭐ is always appreciated.**

</div>
