# =============================================================================
#  FROM-SCRATCH REVISION FILE — ROUND I (PyTorch Coding)
# =============================================================================
#  PROTOCOLE DE RÉVISION (le fichier se lit comme un tuto, se révise comme un test):
#    1. Lis une section, code + commentaires.
#    2. FERME le fichier.
#    3. Réécris la section de mémoire dans un fichier vierge (fichier_vide.py).
#    4. Compare. Note chaque trou: c'est ta liste de révisions précise.
#    5. Ensuite, explique chaque ligne À VOIX HAUTE EN ANGLAIS, comme en review.
#
#  LA CHECKLIST "JE SAIS" (le niveau demandé au Round I) :
#    [ ] Section 1  : tokenizer + get_batch (les cibles décalées d'un token)
#    [ ] Section 2  : Bigram model + boucle + génération        <- MINIMUM VITAL
#    [ ] Section 3  : MLP à contexte (le pont vers le GPT)      <- LE VRAI JALON
#    [ ] Section 4  : le "mathematical trick" (agrégation pondérée)
#    [ ] Section 5  : Head causal (à EXPLIQUER les yeux fermés, à réécrire = bonus)
#    [ ] Section 6  : MultiHead + FeedForward + Block
#    [ ] Section 7  : GPT complet (lecture + explication)
#    [ ] Section 8  : la boucle de training canonique avec eval
#
#  Données: input.txt (tiny shakespeare) dans le même dossier. Si absent,
#  le script le télécharge; sinon il utilise un mini-corpus embarqué.
# =============================================================================

import torch
import torch.nn as nn
from torch.nn import functional as F

# region AncienExo
# -----------------------------------------------------------------------------
# SECTION 1 — DATA + TOKENIZER + BATCHING
# Ce qu'il faut savoir dire: "The model never sees characters, only integers.
# One training example = a window of block_size tokens (x) and the same window
# shifted by one token (y): at every position, x[t] must predict y[t]."
# -----------------------------------------------------------------------------

def load_text():
    try:
        with open('input.txt', 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        import urllib.request
        url = ('https://raw.githubusercontent.com/karpathy/char-rnn/''master/data/tinyshakespeare/input.txt')
        try:
            urllib.request.urlretrieve(url, 'input.txt')
            with open('input.txt', 'r', encoding='utf-8') as f:
                return f.read()
        except Exception:
            # mini-corpus de secours pour que le script tourne partout
            return ("First Citizen:\nWe are accounted poor citizens.\n" * 200)

text = load_text()

# the vocabulary: every unique character that occurs in the text
chars = sorted(list(set(text)))
vocab_size = len(chars)

# character <-> integer mappings. This IS the tokenizer (char level).
stoi = {ch: i for i, ch in enumerate(chars)}          # string -> int
itos = {i: ch for i, ch in enumerate(chars)}          # int -> string
encode = lambda s: [stoi[c] for c in s]               # "hii" -> [list of ints]
decode = lambda l: ''.join([itos[i] for i in l])       # [ints] -> "hii"

# encode the whole dataset into one long tensor of integers
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))                               # 90/10 train/val split
train_data, val_data = data[:n], data[n:]

# hyperparameters (know what each one means, in one sentence)
batch_size = 32    # how many independent sequences we process in parallel (B)
block_size = 8     # maximum context length: the model sees T=8 tokens (T)
n_embd = 64        # the "channel" dimension of each token vector (C)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_batch(split):
    """Sample a batch of (x, y) pairs: y is x shifted by ONE token."""
    data = train_data if split == 'train' else val_data
    # random starting positions for the block_size windows
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # x: the window, y: the same window shifted by one -> next-token targets
    x = torch.stack([data[i:i + block_size] for i in ix])         # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix]) # (B, T)
    x, y = x.to(device), y.to(device)
    return x, y

# -----------------------------------------------------------------------------
# SECTION 2 — THE BIGRAM MODEL (minimum vital, à réécrire de mémoire)
# Ce qu'il faut savoir dire: "The model IS a lookup table: row i holds the
# logits for the token that follows token i. No context at all: each position
# predicts independently from a single token."
# -----------------------------------------------------------------------------

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are both (B, T) tensors of integers
        logits = self.token_embedding_table(idx)          # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            # cross_entropy wants (N, C) predictions and (N,) targets:
            # we fold the batch and time dimensions together
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        """Autoregressive generation: sample, append, repeat."""
        # idx is (B, T) of integers: the current context
        for _ in range(max_new_tokens):
            logits, _ = self(idx)                  # (B, T, vocab)
            logits = logits[:, -1, :]               # keep the LAST time step (B, vocab)
            probs = F.softmax(logits, dim=-1)      # logits -> probabilities (B, vocab)
            idx_next = torch.multinomial(probs, num_samples=1)   # sample (B, 1)
            idx = torch.cat((idx, idx_next), dim=1) # append: (B, T+1)
        return idx

def train_bigram():
    model = BigramLanguageModel(vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for it in range(3000):
        xb, yb = get_batch('train')                # 1. sample a batch
        logits, loss = model(xb, yb)                # 2. forward
        optimizer.zero_grad(set_to_none=True)      # 3. reset the gradients
        loss.backward()                            # 4. backprop
        optimizer.step()                           # 5. update the weights
        if it % 500 == 0:
            print(f"bigram step {it}: loss {loss.item():.4f}")
    # sanity check: the loss should start around -ln(1/65) ~ 4.17 (random guess)
    # and end around 2.5. If not, there is a bug in the loop.
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(model.generate(context, max_new_tokens=300)[0].tolist()))

# -----------------------------------------------------------------------------
# SECTION 3 — THE MLP WITH CONTEXT (le pont: le "VRAI JALON")
# La vidéo ne code pas ce modèle explicitement, c'est le chaînon manquant:
# "The bigram sees ONE token. Here each token looks up its embedding, we add
# a position embedding, and a small MLP predicts the next token from the
# CONCATENATION of the whole context window. This is Bengio 2003, the direct
# ancestor of the GPT."
# -----------------------------------------------------------------------------

class MLPLanguageModel(nn.Module):

    def __init__(self, vocab_size, n_embd, block_size):
        super().__init__()
        self.block_size = block_size
        # WHAT each token is (its content)
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # WHERE each token is (its position in the window)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # the little MLP: concatenate the context, predict the next token
        self.mlp = nn.Sequential(
            nn.Linear(block_size * n_embd, 4 * n_embd),   # concat of 8 x n_embd
            nn.Tanh(),
            nn.Linear(4 * n_embd, vocab_size),
        )

    def forward(self, idx, targets=None):
        B, T = idx.shape                                # (B, T)
        tok_emb = self.token_embedding_table(idx)        # (B, T, C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device))          # (T, C) broadcast over B
        x = tok_emb + pos_emb                           # (B, T, C)
        x = x.view(B, T * x.size(-1))                    # (B, T*C) flatten the context
        logits = self.mlp(x)                            # (B, vocab)

        if targets is None:
            loss = None
        else:
            # targets are (B, T): position t must predict target t,
            # but our MLP only predicts from the FULL window, so for the
            # training objective we use the target of the LAST position.
            loss = F.cross_entropy(logits, targets[:, -1])
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # crop the context to the last block_size tokens
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)            # (B, vocab)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

def train_mlp():
    model = MLPLanguageModel(vocab_size, n_embd=64, block_size=block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for it in range(3000):
        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if it % 500 == 0:
            print(f"mlp   step {it}: loss {loss.item():.4f}")
    # expected: better than the bigram's ~2.5 on the same task
    context = torch.zeros((1, 8), dtype=torch.long, device=device)
    print(decode(model.generate(context, max_new_tokens=300)[0].tolist()))

# -----------------------------------------------------------------------------
# SECTION 4 — THE MATHEMATICAL TRICK (weighted aggregation)
# Ce qu'il faut savoir dire: "We want each token to become the average of the
# tokens BEFORE it. Naive version: nested for loops. The trick: a triangular
# matrix of weights, row-normalized, times the token matrix. One matmul."
# -----------------------------------------------------------------------------

def mathematical_trick():
    torch.manual_seed(1337)
    B, T, C = 4, 8, 2                       # batch, time, channels
    x = torch.randn(B, T, C)

    # naive version: for each position, average everything up to and including it
    xbow = torch.zeros((B, T, C))
    for b in range(B):
        for t in range(T):
            xprev = x[b, :t + 1]            # (t, C)
            xbow[b, t] = torch.mean(xprev, 0)

    # version 2: a lower-triangular matrix, row-normalized
    wei = torch.tril(torch.ones(T, T))       # 1s below the diagonal, 0s above
    wei = wei / wei.sum(1, keepdim=True)     # each row sums to 1 -> row-averages
    xbow2 = wei @ x                          # (T, T) @ (B, T, C) -> (B, T, C)
    assert torch.allclose(xbow, xbow2)

    # version 3: same thing with a masked softmax (this is where attention comes
    # from: the weights will stop being a fixed average and become DATA-DEPENDENT)
    tril = torch.tril(torch.ones(T, T))
    wei = torch.zeros((T, T))
    wei = wei.masked_fill(tril == 0, float('-inf'))   # -inf above the diagonal
    wei = F.softmax(wei, dim=-1)                      # exp then normalize
    xbow3 = wei @ x
    assert torch.allclose(xbow, xbow3)

    return xbow

# -----------------------------------------------------------------------------
# SECTION 5 — SELF-ATTENTION, ONE HEAD (à EXPLIQUER les yeux fermés)
# Ce qu'il faut savoir dire (l'explication entière, en anglais):
# "Each token emits three vectors: a query (what am I looking for), a key
# (what do I contain), a value (what do I broadcast if you attend to me).
# The score between two tokens is the dot product of query and key. The
# triangular mask sets the future to -inf so the softmax only distributes
# weight over the past. The output is the weighted sum of the values.
# The 1/sqrt(head_size) scaling keeps the softmax from saturating: without
# it, unit-variance inputs give a variance of head_size in the scores,
# the softmax gets peaky, and the gradients vanish."
# -----------------------------------------------------------------------------

class Head(nn.Module):
    """one head of self-attention"""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # a buffer is a tensor that is part of the module state but NOT trained
        self.register_buffer(
            'tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)          # (B, T, hs)
        q = self.query(x)        # (B, T, hs)
        # affinity scores: how much each token wants to attend to each other
        wei = q @ k.transpose(-2, -1) * C ** -0.5     # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        # causal mask: -inf where the future is, so softmax zeroes it out
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)                  # (B, T, T) rows sum to 1
        # weighted aggregation of the values
        v = self.value(x)         # (B, T, hs)
        out = wei @ v             # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

# -----------------------------------------------------------------------------
# SECTION 6 — MULTI-HEAD + FEED-FORWARD + BLOCK
# Ce qu'il faut savoir dire: "Multi-head is several heads in parallel, their
# outputs concatenated and projected back to the embedding dimension: each
# head learns to look for something different. The FeedForward is where each
# token THINKS on what it gathered: two Linear layers with a non-linearity.
# The Block chains them, each preceded by a LayerNorm and followed by a
# residual connection: x = x + f(ln(x)). The residual lets gradients flow."
# -----------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """multiple heads of self-attention in parallel"""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd)  # output projection

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)   # concat on channels
        return self.proj(out)

class FeedForward(nn.Module):
    """a simple linear layer followed by a non-linearity"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """transformer block: communication (attention) then computation (MLP)"""

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head          # 64 // 4 = 16 per head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))          # residual + attention
        x = x + self.ffwd(self.ln2(x))        # residual + feed-forward
        return x

# -----------------------------------------------------------------------------
# SECTION 7 — THE FULL GPT (lecture + explication; la réécriture est un bonus)
# Ce qu'il faut savoir dire: "token embeddings say WHAT the tokens are,
# position embeddings say WHERE they are, the blocks do communication +
# computation, a final LayerNorm, and a linear head projects back to the
# vocabulary. Generation crops the context to the last block_size tokens
# because the position table only has block_size rows."
# -----------------------------------------------------------------------------

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head=4) for _ in range(4)])
        self.ln_f = nn.LayerNorm(n_embd)                 # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)     # projection to vocab

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)        # (B, T, C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device))          # (T, C)
        x = tok_emb + pos_emb                            # (B, T, C)
        x = self.blocks(x)                               # (B, T, C)
        x = self.ln_f(x)                                 # (B, T, C)
        logits = self.lm_head(x)                         # (B, T, vocab)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # crop: the position table has only block_size rows
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                    # (B, vocab)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)      # (B, T+1)
        return idx

# -----------------------------------------------------------------------------
# SECTION 8 — THE CANONICAL TRAINING LOOP (avec eval, à réécrire de mémoire)
# Ce qu'il faut savoir dire: "Every eval_interval steps I estimate train and
# val loss on multiple batches. torch.no_grad because we never build the graph
# for evaluation, model.eval() to disable dropout, then model.train() to go
# back. The three lines in the middle are the entire learning: reset the
# gradients, backprop, update."
# -----------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(model, eval_iters=200):
    out = {}
    model.eval()                       # disable dropout / batchnorm
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()                      # back to training mode
    return out

def train_model(model, max_iters=3000, eval_interval=300, lr=1e-3):
    model = model.to(device)
    print(sum(p.numel() for p in model.parameters()) / 1e6, 'M parameters')
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for it in range(max_iters):
        if it % eval_interval == 0 or it == max_iters - 1:
            losses = estimate_loss(model, eval_iters=100)
            print(f"step {it}: train {losses['train']:.4f}, val {losses['val']:.4f}")
        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))

# -----------------------------------------------------------------------------
# MAIN — le script tourne de bout en bout: bigram -> MLP -> trick -> GPT.
# Modifie les valeurs pour réviser plus vite ou plus longtemps.
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    torch.manual_seed(1337)

    print("=" * 60)
    print("SECTION 2 — bigram (minimum vital)")
    print("=" * 60)
    train_bigram()

    print("=" * 60)
    print("SECTION 3 — MLP with context (le vrai jalon)")
    print("=" * 60)
    train_mlp()

    print("=" * 60)
    print("SECTION 4 — the mathematical trick")
    print("=" * 60)
    mathematical_trick()
    print("weighted aggregation OK: naive == matmul == masked softmax")

    print("=" * 60)
    print("SECTION 7-8 — full GPT (small, CPU-friendly)")
    print("=" * 60)
    train_model(GPTLanguageModel(),
                max_iters=1000, eval_interval=200, lr=1e-3)

# =============================================================================
#  ANNEXE — LES RÉFLEXES DE DEBUG (à relire la veille de la ronde)
#  1. shape mismatch      -> print(x.shape) at every step, check (B, T, C)
#  2. device mismatch     -> .to(device) everywhere, one device variable
#  3. loss not going down -> overfit ONE batch first (if it can't, it's a bug)
#  4. loss exploding/NaN  -> lr too high, or zero_grad forgotten (accumulation)
#  5. good train, bad eval-> model.eval() forgotten, dropout still active
#  6. double softmax      -> CrossEntropyLoss takes RAW logits, never pre-softmax
# =============================================================================
# endregion

# region GPT Avec comm
# ---------------------------------------------------------------------------
# GPT SQUELETTE — VERSION ENTRETIEN
# La meme ossature lisible, avec les deux attentes d'un coding interview :
#
#   1. PRE-NORM : LayerNorm dans le Block, la question quasi systematique
#   2. MULTIHEAD VECTORISEE : une seule projection C->3C, toutes les heads
#      traitees en parallele (au lieu d'une ModuleList de Heads separees)
#
# Ce qui reste retire (les 5% de finition de Karpathy, a lire, pas a memoriser):
#   - dropout
#   - _init_weights (N(0, 0.02))
#
# A comparer avec la version squelette precedente : les 4 gestes de l'attention
# sont TOUJOURS la, dans le meme ordre — simplement executes pour toutes les
# heads d'un coup. C'est la meme mecanique, sans boucle.
# ---------------------------------------------------------------------------

import torch
import torch.nn as nn
from torch.nn import functional as F

# ----------------------------- hyperparametres ----------------------------
batch_size = 16      # sequences en parallele (B)
block_size = 32      # fenetre maximale de contexte (T)
max_iters = 3000
eval_interval = 300
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
n_embd = 64          # C : la largeur des fiches (le "dossier" de chaque token)
n_head = 4           # nombre de lunettes en parallele
n_layer = 4          # nombre d'etages (Blocks) empiles
# ---------------------------------------------------------------------------

torch.manual_seed(1337)

# ----------------------------- donnees -------------------------------------
# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split):
    # fenetres aleatoires : x = le contexte, y = la meme fenetre decalee de 1
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])         # (B, T)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])     # (B, T) : y[t] = x[t+1]
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(20)
        for k in range(20):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# ===========================================================================
# MULTIHEAD VECTORISEE : les n_head lunettes traitees d'un seul geste.
# Une seule projection produit q, k et v pour TOUTES les heads ; ensuite on
# "plie" le tenseur pour que chaque head devienne une feuille du batch, et
# les 4 gestes s'executent pour toutes les heads en parallele.
# ===========================================================================
class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention, in one batched computation """

    def __init__(self, num_heads, head_size):
        super().__init__()
        assert num_heads * head_size == n_embd   # les heads couvrent exactement C
        self.num_heads = num_heads
        self.head_size = head_size
        # UNE projection pour q, k et v d'un coup : C -> 3C
        # (remplace les 4 heads x 3 Linear de la version ModuleList)
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        # la recombinaison, comme avant : apres le recollage des heads,
        # on re-melange pour que les lunettes se parlent
        self.proj = nn.Linear(n_embd, n_embd)
        # le masque causal : triangle inferieur. BUFFER, pas un parametre :
        # il voyage avec le modele mais l'optimizer ne le touche jamais.
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape

        qkv = self.qkv(x)                                    # (B, T, 3C)
        q, k, v = qkv.split(C, dim=-1)                       # 3 x (B, T, C)

        # le pliage qui rend tout parallele :
        # (B, T, C) -> (B, T, nh, hs) -> transpose -> (B, nh, T, hs)
        # chaque head devient une "feuille" du batch, comme un 2e batch imbrique
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)   # (B, nh, T, hs)
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2)   # (B, nh, T, hs)
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2)   # (B, nh, T, hs)

        # geste 1 : CHERCHER - affinites, toutes heads d'un coup
        wei = q @ k.transpose(-2, -1) * self.head_size**-0.5   # (B, nh, T, hs) @ (B, nh, hs, T) -> (B, nh, T, T)

        # geste 2 : INTERDIRE - le futur a -inf (exp(-inf) = 0 apres softmax)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))   # (B, nh, T, T)

        # geste 3 : NORMALISER - chaque ligne de chaque head somme a 1
        wei = F.softmax(wei, dim=-1)                            # (B, nh, T, T)

        # geste 4 : ABSORBER - melange pondere des valeurs
        out = wei @ v                                           # (B, nh, T, T) @ (B, nh, T, hs) -> (B, nh, T, hs)

        # on recolle les heads : (B, nh, T, hs) -> (B, T, nh, hs) -> (B, T, C)
        # contiguous() : transpose rend le tenseur non-contigu, view exige la contiguite
        out = out.transpose(1, 2).contiguous().view(B, T, C)   # (B, T, C)
        out = self.proj(out)                                    # (B, T, C)
        return out

# ===========================================================================
# FEEDFORWARD (le MLP) : la cuisine. Position par position, aucun echange.
# ===========================================================================
class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # on elargit le plan de travail : 64 -> 256
            nn.ReLU(),                       # on coupe les negatifs
            nn.Linear(4 * n_embd, n_embd),   # on recompresse : 256 -> 64
        )

    def forward(self, x):
        return self.net(x)                   # (B, T, C) -> (B, T, C)

# ===========================================================================
# BLOCK : l'etage. Communication puis digestion, chacune via son pont.
# PRE-NORM : on normalise l'ENTREE de chaque sous-couche ; le residu reste pur.
# ===========================================================================
class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)   # la communication
        self.ffwd = FeedForward(n_embd)                    # la digestion
        self.ln1 = nn.LayerNorm(n_embd)                   # normalise AVANT l'attention
        self.ln2 = nn.LayerNorm(n_embd)                   # normalise AVANT la cuisine

    def forward(self, x):
        # pont residuel pre-norm : x avance intact, chaque sous-couche ajoute
        # sa contribution calculee sur une version stabilisee de x.
        # (post-norm serait x = self.ln1(x + self.sa(x)) : le residu serait
        #  alors perturbe par la normalisation, plus dur a empiler)
        x = x + self.sa(self.ln1(x))      # 1. les positions echangent
        x = x + self.ffwd(self.ln2(x))    # 2. chacune cuisine ce qu'elle a recu
        return x

# ===========================================================================
# LE MODELE : l'orchestration complete.
# ===========================================================================
class GPTSquelette(nn.Module):

    def __init__(self):
        super().__init__()
        # QUI : une fiche apprise par token (65 x 64)
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # OU : une fiche apprise par position (32 x 64), ajoutee a l'entree
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # les 4 etages empiles : meme plan, nombres appris differents
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        # le LayerNorm final : le dossier arrive normalise devant le lm_head
        self.ln_f = nn.LayerNorm(n_embd)
        # les 65 recettes : le traducteur du dossier vers le vocabulaire
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # index -> lookup de la fiche, puis + tag de position : le vecteur fusionne
        tok_emb = self.token_embedding_table(idx)                    # (B, T, C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device))                     # (T, C), broadcaste sur B
        x = tok_emb + pos_emb                                        # (B, T, C)

        # les 4 etages : enrichissement bloc par bloc
        x = self.blocks(x)                                           # (B, T, C)
        x = self.ln_f(x)                                             # (B, T, C)

        # le pronostic : 65 cocktails appris depuis le dossier de 64 nombres
        logits = self.lm_head(x)                                     # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            # on PLIE (B, T) -> (B*T) : une ligne = une prediction independante
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # crop : la table des positions n'a que 32 lignes
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            # on ne garde que le pronostic de la DERNIERE position
            logits = logits[:, -1, :]                       # (B, C)
            probs = F.softmax(logits, dim=-1)              # la loterie
            # on TIRE (pas argmax) : c'est pour ca que deux generations different
            idx_next = torch.multinomial(probs, num_samples=1)   # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)        # (B, T+1)
        return idx

# ===========================================================================
# LA GRANDE BOUCLE
# ===========================================================================
model = GPTSquelette().to(device)
print(f"{sum(p.numel() for p in model.parameters()):,} parametres a sculpter")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train {losses['train']:.4f} | val {losses['val']:.4f}")

    # 1. tirer un batch    2. forward (activations)    3. loss
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    # 4. remettre les accumulateurs a zero (sinon les gradients se somment)
    optimizer.zero_grad(set_to_none=True)
    # 5. backward : le gradient remonte A TRAVERS les activations
    loss.backward()
    # 6. LE SEUL moment ou les parametres bougent
    optimizer.step()

# attendu : de ~4.2 (depart aleatoire, ln(65)) vers ~2.0-2.2.
# le bigram plafonnait a ~2.5 : si tu passes sous 2.5, le contexte a servi.

# generation
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))
# endregion


# region NoComments
import torch
import torch.nn as nn
from torch.nn import functional as F

batch_size = 16
block_size = 32
max_iters = 3000
eval_interval = 300
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
n_embd = 64
n_head = 4
n_layer = 4

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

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

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(20)
        for k in range(20):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        assert num_heads * head_size == n_embd
        self.num_heads = num_heads
        self.head_size = head_size
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        wei = q @ k.transpose(-2, -1) * self.head_size**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        out = wei @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTSquelette(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = GPTSquelette().to(device)
print(sum(p.numel() for p in model.parameters()), 'parametres')

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train {losses['train']:.4f} | val {losses['val']:.4f}")
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))
# endregion
