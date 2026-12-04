# =============================================================================
#  BIGRAM VISUAL — vois chaque tensor créé par le modèle, etape par etape
# =============================================================================
#  Run:   python bigram_visual.py
#  Sortie: un dossier bigram_viz/ avec une image par etape (step1..step8),
#         + explications bilingues dans la console.
#
#  Lis les images DANS L'ORDRE. Chaque image repond a une question:
#    STEP 1  : a quoi ressemble le "vocabulaire" ?          (stoi / itos)
#    STEP 2  : le texte encode = un long tensor d'entiers
#    STEP 3  : une fenetre x et sa cible y (decalee d'UN token)
#    STEP 4  : la table dans __init__ (LA "matrice de poids" du bigram)
#    STEP 5  : forward: idx -> logits (B, T, C)
#    STEP 6  : le reshape (B,T,C) -> (B*T, C) pour la loss
#    STEP 7  : softmax + cross entropy: ou est la "bonne" reponse ?
#    STEP 8  : la loss descend pendant l'entrainement
#    STEP 9  : generation: sampler avec multinomial
# =============================================================================

import os
import torch
import torch.nn as nn
from torch.nn import functional as F
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# le dossier est TOUJOURS cree a cote du fichier .py, peu importe
# le repertoire depuis lequel tu lances la commande
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bigram_viz")
os.makedirs(OUT_DIR, exist_ok=True)
print(f"Images will be saved in: {os.path.abspath(OUT_DIR)}")

# -----------------------------------------------------------------------------
# data setup (identique au fichier de revision)
# -----------------------------------------------------------------------------

def load_text():
    try:
        with open('input.txt', 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        import urllib.request
        url = ('https://raw.githubusercontent.com/karpathy/char-rnn/'
               'master/data/tinyshakespeare/input.txt')
        try:
            urllib.request.urlretrieve(url, 'input.txt')
            with open('input.txt', 'r', encoding='utf-8') as f:
                return f.read()
        except Exception:
            return ("First Citizen:\nWe are accounted poor citizens.\n"
                    "The king is a good king.\n" * 200)

text = load_text()
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

torch.manual_seed(1337)
batch_size, block_size = 4, 8       # petit: B=4 et T=8 pour que ce soit lisible

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y

def say(step, en, fr):
    print(f"\n--- STEP {step} ---")
    print(en)
    print(fr)

def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"   -> image: {path}")

ACCENT = "#0B3D59"
ORANGE = "#E8A33D"

# -----------------------------------------------------------------------------
# STEP 1 — the vocabulary
# -----------------------------------------------------------------------------
say(1,
    "The model never sees characters, only integers. We build the mapping "
    "stoi (char -> int) and itos (int -> char).",
    "Le modele ne voit jamais des caracteres, seulement des entiers. "
    "On construit stoi et itos.")

fig, ax = plt.subplots(figsize=(12, 3))
ax.axis("off")
ax.set_title(f"STEP 1 — the vocabulary: {vocab_size} unique characters -> integers",
             fontsize=13, fontweight="bold", color=ACCENT)
# 4 rows of vocab display
per_row = 16
nrows = (vocab_size + per_row - 1) // per_row
for r in range(nrows):
    chunk = chars[r * per_row:(r + 1) * per_row]
    ids = [stoi[c] for c in chunk]
    disp = "   ".join(f"{repr(c)[1:-1]:>2}" for c in chunk)
    disp2 = "  ".join(f"{i:>2}" for i in ids)
    ax.text(0.01, 0.85 - r * (0.8 / max(nrows, 1)), disp, fontsize=13,
            family="monospace", va="top")
    ax.text(0.01, 0.85 - r * (0.8 / max(nrows, 1)) - 0.09, disp2,
            fontsize=11, family="monospace", va="top", color=ORANGE)
save(fig, "step1_vocab.png")

# -----------------------------------------------------------------------------
# STEP 2 — the text becomes ONE long tensor of integers
# -----------------------------------------------------------------------------
say(2,
    "encode(text) turns the whole dataset into a single tensor of integers. "
    "This is all the model will ever see.",
    "encode(text) transforme tout le dataset en un seul tensor d'entiers. "
    "C'est TOUT ce que le modele verra jamais.")

show = data[:120]
fig, ax = plt.subplots(figsize=(12, 2.6))
ax.imshow(show.view(1, -1).numpy(), cmap="viridis", aspect="auto")
ax.set_title("STEP 2 — the text encoded: one integer per character "
             f"(first 120 chars, vocab={vocab_size})",
             fontsize=12, fontweight="bold", color=ACCENT)
ax.set_xlabel("position in the dataset", fontsize=10)
ax.set_yticks([])
ax.set_xticks(range(0, 120, 20))
save(fig, "step2_data.png")

# -----------------------------------------------------------------------------
# STEP 3 — one window x and its target y (shifted by ONE token)
# -----------------------------------------------------------------------------
say(3,
    "A training example: x is a window of block_size tokens, y is THE SAME "
    "WINDOW SHIFTED BY ONE. At every position, x[t] must predict y[t].",
    "Un exemple d'entrainement: x est une fenetre de 8 tokens, y est la MEME "
    "fenetre DECALEE D'UN. A chaque position, x[t] doit predire y[t].")

i0 = 0
x_ex = train_data[i0:i0 + block_size]
y_ex = train_data[i0 + 1:i0 + block_size + 1]

fig, ax = plt.subplots(figsize=(12, 4.6))
ax.axis("off")
ax.set_title("STEP 3 — x and y: y = x shifted by ONE token",
             fontsize=13, fontweight="bold", color=ACCENT)
for t in range(block_size):
    cx, cy = 0.06 + t * 0.115, 0.45
    # x cell
    ax.add_patch(plt.Rectangle((cx - 0.045, cy - 0.09), 0.09, 0.18,
                 facecolor="#DDEBF0", edgecolor=ACCENT, lw=1.4))
    ax.text(cx, cy - 0.02, repr(itos[x_ex[t].item()])[1:-1], ha="center",
            fontsize=15, family="monospace")
    ax.text(cx, cy + 0.13, str(x_ex[t].item()), ha="center", fontsize=9,
            color=ORANGE)
    # y cell (one step to the right visually aligned)
    ax.add_patch(plt.Rectangle((cx + 0.055, cy - 0.32), 0.09, 0.18,
                 facecolor="#FBEEE1", edgecolor=ORANGE, lw=1.4))
    ax.text(cx + 0.1, cy - 0.23, repr(itos[y_ex[t].item()])[1:-1], ha="center",
            fontsize=15, family="monospace")
    # arrow x[t] -> y[t]
    ax.annotate("", xy=(cx + 0.1, cy - 0.14), xytext=(cx, cy + 0.09),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1))
    ax.text(cx + 0.02, cy - 0.13, f"{t}", fontsize=8, color="gray")
ax.text(0.01, 0.80, "x  (input)  : ", fontsize=12, family="monospace",
        fontweight="bold", color=ACCENT)
ax.text(0.01, 0.25, "y  (target) : ", fontsize=12, family="monospace",
        fontweight="bold", color=ORANGE)
ax.text(0.01, 0.02, "at every position t:  the model sees x[:t+1] "
        "and must predict y[t]", fontsize=11, style="italic")
save(fig, "step3_xy.png")

# -----------------------------------------------------------------------------
# the model (identique au fichier de revision)
# -----------------------------------------------------------------------------
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)   # (B, T, C)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits_f = logits.view(B * T, C)
            loss = F.cross_entropy(logits_f, targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = BigramLanguageModel(vocab_size)

# -----------------------------------------------------------------------------
# STEP 4 — the table created in __init__ (the "weights" of the bigram)
# -----------------------------------------------------------------------------
say(4,
    "THE model IS this table: vocab_size x vocab_size. Row i holds the "
    "logits for 'the token that comes after token i'. Trained = moving "
    "the numbers in this table.",
    "LE modele EST cette table: ligne i = logits pour 'le token qui suit "
    "le token i'. Entrainer = bouger les nombres de cette table.")

W = model.token_embedding_table.weight.detach().numpy()
fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [3, 2]})
im = axes[0].imshow(W, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
axes[0].set_title(f"nn.Embedding({vocab_size}, {vocab_size}) — the whole model at init\n"
                  "(random noise: knows nothing yet)", fontsize=11,
                  fontweight="bold", color=ACCENT)
axes[0].set_xlabel("logit for next char (columns)")
axes[0].set_ylabel("current char (rows: row i = 'after token i')")
fig.colorbar(im, ax=axes[0], fraction=0.046)
# zoom on one row
row = stoi['e']
axes[1].bar(range(vocab_size), W[row])
axes[1].set_title(f"zoom: row {row} = 'e' — logits for the NEXT char\n"
                  "at init: no preference yet", fontsize=11,
                  fontweight="bold", color=ACCENT)
axes[1].set_xticks(range(vocab_size))
axes[1].set_xticklabels([repr(c)[1:-1] for c in chars], fontsize=6)
plt.tight_layout()
save(fig, "step4_table.png")

# -----------------------------------------------------------------------------
# STEP 5 — forward: idx (B,T) -> logits (B,T,C)
# -----------------------------------------------------------------------------
say(5,
    "forward(): each integer in idx PICKS A ROW of the table. "
    "x (B, T) ints in -> logits (B, T, C) floats out. C = vocab_size.",
    "forward(): chaque entier de idx CHOISIT UNE LIGNE de la table. "
    "x (B,T) entiers -> logits (B,T,C) reels.")

xb, yb = get_batch('train')
logits, _ = model(xb, yb)          # (B, T, C)
b = 0                              # look at the first sequence of the batch
fig, axes = plt.subplots(2, 1, figsize=(12, 6))
axes[0].axis("off")
axes[0].set_title("STEP 5 — forward: (B, T) ints in -> (B, T, C) logits out",
                  fontsize=13, fontweight="bold", color=ACCENT)
for t in range(block_size):
    cx = 0.04 + t * 0.115
    axes[0].add_patch(plt.Rectangle((cx - 0.04, 0.35), 0.08, 0.3,
                      facecolor="#DDEBF0", edgecolor=ACCENT, lw=1.2))
    axes[0].text(cx, 0.5, str(xb[b, t].item()), ha="center", fontsize=13,
                 family="monospace")
    axes[0].text(cx, 0.28, repr(itos[xb[b, t].item()])[1:-1], ha="center",
                 fontsize=10, color=ORANGE)
axes[0].text(0.005, 0.7, f"x[b]  (B,T) = {xb[b].tolist()}", fontsize=11,
             family="monospace")
im = axes[1].imshow(logits[b].detach().numpy(), cmap="viridis", aspect="auto")
axes[1].set_xlabel(f"C = {vocab_size} (logits per position)")
axes[1].set_ylabel("T = position")
axes[1].set_title(f"logits[b] — shape (T, C) = ({block_size}, {vocab_size})",
                  fontsize=11, color=ACCENT)
fig.colorbar(im, ax=axes[1], fraction=0.02)
plt.tight_layout()
save(fig, "step5_logits.png")

# -----------------------------------------------------------------------------
# STEP 6 — the reshape for the loss: (B,T,C) -> (B*T, C)
# -----------------------------------------------------------------------------
say(6,
    "cross_entropy wants (N, C) predictions and (N,) targets. We fold "
    "batch and time together: every position becomes ONE independent "
    "prediction problem.",
    "cross_entropy attend des predictions (N, C) et des cibles (N,). "
    "On replie batch et temps: chaque position devient UN probleme de "
    "prediction independant.")

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.axis("off")
ax.set_title("STEP 6 — view(B*T, C): all positions become independent examples",
             fontsize=13, fontweight="bold", color=ACCENT)
Lf = logits.view(batch_size * block_size, -1).detach().numpy()
ax.imshow(Lf, cmap="viridis", aspect="auto", extent=[0.5, vocab_size + 0.5,
                                                     B_T := batch_size * block_size, -1])
ax.set_xlabel("C (logits)")
ax.set_ylabel("the B*T = 32 positions\n(batch 1..4 stacked)")
for k in range(0, batch_size * block_size, block_size):
    ax.axhline(k, color="white", lw=2)
    ax.text(vocab_size + 1, k + 4, f"seq {k // block_size}",
            fontsize=9, color=ORANGE)
ax.set_title("STEP 6 — logits.view(B*T, C)  +  targets.view(B*T)",
             fontsize=13, fontweight="bold", color=ACCENT)
save(fig, "step6_reshape.png")

# -----------------------------------------------------------------------------
# STEP 7 — softmax + cross entropy: where is the right answer?
# -----------------------------------------------------------------------------
say(7,
    "At one position: softmax turns logits into a distribution over the "
    "vocabulary. The loss is -log(prob of the TRUE next char). Random "
    "model: prob ~ 1/65, loss ~ ln(65) ~ 4.18. This number is your "
    "sanity check.",
    "A une position: softmax transforme les logits en distribution. "
    "La loss = -log(proba du VRAI char suivant). Modele aleatoire: "
    "proba ~ 1/65, loss ~ ln(65) ~ 4.18. Ce nombre est ton sanity check.")

t_show = 4
row_logits = logits[b, t_show].detach()
probs = F.softmax(row_logits, dim=-1)
target_char = yb[b, t_show].item()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].bar(range(vocab_size), probs.detach().numpy(), color="#9DC3C6")
axes[0].bar(target_char, probs[target_char].item(), color="red")
axes[0].set_title(f"softmax(logits[b, {t_show}]) — distribution over the vocab\n"
                  f"RED = the true next char ({repr(itos[target_char])[1:-1]}), "
                  f"prob={probs[target_char].item():.3f}",
                  fontsize=10, color=ACCENT)
axes[0].set_xticks(range(vocab_size))
axes[0].set_xticklabels([repr(c)[1:-1] for c in chars], fontsize=6)
baseline = torch.tensor(1.0 / vocab_size)
axes[1].axhline(float(torch.log(baseline)), color="gray", ls="--",
               label=f"random guess: ln({vocab_size}) = {torch.log(baseline):.2f}")
losses_hist = []
axes[1].set_title("loss at one position = -log(prob of the true char)",
                  fontsize=10, color=ACCENT)
axes[1].legend()
axes[1].set_xticks([])
plt.tight_layout()
save(fig, "step7_softmax_loss.png")

# -----------------------------------------------------------------------------
# STEP 8 — training: watch the loss go down
# -----------------------------------------------------------------------------
say(8,
    "The loop: forward -> loss -> zero_grad -> backward -> step. "
    "Each step nudges the table. The loss falls from ~4.2 (random) "
    "to ~2.5 (bigram limit).",
    "La boucle: forward -> loss -> zero_grad -> backward -> step. "
    "Chaque step ajuste la table. La loss passe de ~4.2 (aleatoire) "
    "a ~2.5 (limite du bigram).")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
losses_hist = []
for it in range(2000):
    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if it % 25 == 0:
        losses_hist.append(loss.item())

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(range(0, 2000, 25), losses_hist, color=ACCENT, lw=2)
ax.axhline(np.log(vocab_size), color="gray", ls="--",
           label=f"random guess: ln({vocab_size}) = {np.log(vocab_size):.2f}")
ax.set_title("STEP 8 — training the bigram: the loss curve",
             fontsize=13, fontweight="bold", color=ACCENT)
ax.set_xlabel("iteration")
ax.set_ylabel("cross-entropy loss")
ax.legend()
plt.tight_layout()
save(fig, "step8_training.png")

# -----------------------------------------------------------------------------
# STEP 9 — generation: sample with multinomial, append, repeat
# -----------------------------------------------------------------------------
say(9,
    "generate(): take the logits of the LAST position, softmax them, "
    "SAMPLE from the distribution (multinomial, not argmax), append, "
    "repeat. Sampling -> variety; argmax -> the model repeats itself.",
    "generate(): on prend les logits de la DERNIERE position, softmax, on "
    "ECHANTILLONE (multinomial, pas argmax), on append, on repete. "
    "L'echantillonnage donne de la variete; argmax repeterait la meme chose.")

model.eval()
context = torch.zeros((1, 1), dtype=torch.long)
gen = model.generate(context, max_new_tokens=120)
probs_last = F.softmax(model(torch.tensor([[0]]))[0][0, -1], dim=-1).detach()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2),
                         gridspec_kw={"width_ratios": [3, 2]})
axes[0].bar(range(vocab_size), probs_last.numpy(), color="#9DC3C6")
axes[0].set_title("probabilities for the FIRST generated char "
                  "(from context = [0])", fontsize=10, color=ACCENT)
axes[0].set_xticks(range(vocab_size))
axes[0].set_xticklabels([repr(c)[1:-1] for c in chars], fontsize=6)
gen_text = decode(gen[0].tolist())
axes[1].axis("off")
axes[1].set_title("120 generated characters", fontsize=10, color=ACCENT)
axes[1].text(0.0, 0.95, "\n".join(gen_text[i:i + 20] for i in
             range(0, len(gen_text), 20)), fontsize=10, family="monospace",
             va="top")
plt.tight_layout()
save(fig, "step9_generate.png")

# final comparison: the trained table
fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [3, 2]})
im = axes[0].imshow(model.token_embedding_table.weight.detach().numpy(),
                    cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
axes[0].set_title("the SAME table AFTER training: structure appeared\n"
                  "(compare with STEP 4 — it learned which chars follow which)",
                  fontsize=11, fontweight="bold", color=ACCENT)
fig.colorbar(im, ax=axes[0], fraction=0.046)
axes[1].bar(range(vocab_size),
            model.token_embedding_table.weight.detach().numpy()[stoi['e']])
axes[1].set_title("row 'e' after training: the model now has preferences\n"
                  "(e.g. 'r', ' ', 'n' become likely after 'e')",
                  fontsize=11, fontweight="bold", color=ACCENT)
axes[1].set_xticks(range(vocab_size))
axes[1].set_xticklabels([repr(c)[1:-1] for c in chars], fontsize=6)
plt.tight_layout()
save(fig, "step10_table_after.png")

print("\n" + "=" * 60)
print("DONE. Open the folder bigram_viz/ and read step1..step10 in order.")
print("FIN. Ouvre le dossier bigram_viz/ et lis step1..step10 dans l'ordre.")
print("=" * 60)
