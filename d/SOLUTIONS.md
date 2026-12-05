# =============================================================================
#  BUG HUNT — SOLUTIONS (a ne lire QU'APRES avoir chasse, ou apres 15 min de blocage)
# =============================================================================

Les 6 bugs, du plus visible au plus sournois, avec le symptome, la cause,
le fix, et la phrase anglaise a savoir dire en entretien.

---

## BUG 1 — les cibles en float (CRASH au premier run)

- **Symptome** : crash immediate, message du type
  *"expected scalar type Long but found Float"* (ou ValueError de cross_entropy).
- **Cause** : `cross_entropy` exige des cibles entieres (indices de classe,
  dtype `torch.long`), pas des probabilites ni des floats.
- **Fix** : `y_train = y_train.long()` (ou ne pas les convertir en float du tout —
  elles sont deja des entiers a la creation!).
- **Phrase en anglais** : *"Cross-entropy expects class indices as long
  integers, not floats. The error message literally says it — reading it
  carefully was the whole fix."*
- **Lecon** : le message d'erreur PyTorch est un allie, pas un adversaire.

---

## BUG 2 — la couche creee DANS forward (SILENCIEUX, le plus sournois)

- **Symptome** : le modele "entraine" mais reste medicore (~0.5-0.7), la loss
  baisse un peu puis stagne, quelle que soit le learning rate.
- **Cause** : `nn.Linear(2, 16)` cree un NOUVELLE couche a chaque appel de
  forward, avec des poids aleatoires. Ces poids ne sont pas dans
  `model.parameters()` (donc jamais optimises) et changent a chaque batch.
  C'est comme re-tirer un dee a chaque step.
- **Fix** : declarer la couche dans `__init__` :
  ```python
  def __init__(self):
      super().__init__()
      self.hidden = nn.Linear(2, 16)
      self.head = nn.Linear(16, 2)
  def forward(self, x):
      return self.head(F.relu(self.hidden(x)))
  ```
- **Phrase en anglais** : *"The layer was created inside forward, so it's
  re-initialized randomly at every call and never registered as a parameter —
  it was never trained at all."*
- **Lecon** : tout ce qui est trainable vit dans `__init__`. `forward` ne
  cree jamais de couche.

---

## BUG 3 — double softmax (SILENCIEUX)

- **Symptome** : la loss descend, mais trop lentement, et plafonne plus haut
  que prevu. Aucune erreur.
- **Cause** : `F.cross_entropy` applique DEJA `log_softmax` en interne.
  Lui donner des probabilites (post-softmax) ecrase les gradients.
- **Fix** : supprimer le `F.softmax(...)` dans forward ; renvoyer les LOGITS bruts.
- **Phrase en anglais** : *"Cross-entropy takes raw logits — it applies
  log-softmax internally. Softmaxing before the loss is double softmaxing,
  which dampens the gradients."*
- **Lecon** : connaitre le CONTRAT de chaque fonction de loss.

---

## BUG 4 — zero_grad absent (SILENCIEUX, erratique)

- **Symptome** : la loss oscille, remonte, devient instable ; l'entrainement
  "marche parfois" sans qu'on sache pourquoi.
- **Cause** : sans `optimizer.zero_grad()`, les gradients des steps
  precedents s'ADDITIONNENT au lieu d'etre remplaces. Le modele fait des pas
  de plus en plus grands (environ step_count fois le vrai gradient).
- **Fix** : ajouter `optimizer.zero_grad(set_to_none=True)` avant `loss.backward()`.
- **Phrase en anglais** : *"PyTorch accumulates gradients by design — that's
  what you want for gradient accumulation across sub-batches, but here we
  must zero them every step."*
- **Lecon bonus** : savoir expliquer POURQUOI PyTorch accumule (c'est une
  feature, pas un bug de design).

---

## BUG 5 — eval sans no_grad ni model.eval() (mineur mais reel)

- **Symptome** : pas d'erreur visible ; consommation memoire superieure au
  necessaire (le graph de calcul est construit pour rien), et si le modele
  avait du dropout ou du batchnorm, l'eval serait fausse/bruitee.
- **Cause** : en evaluation, on n'entraine pas : (a) `torch.no_grad()` coupe
  la construction du graph, (b) `model.eval()` met les couches statistiques
  en mode inference.
- **Fix** :
  ```python
  model.eval()
  with torch.no_grad():
      out = model(X_val)
      ...
  ```
- **Phrase en anglais** : *"In eval I wrap the forward in no_grad so we don't
  build the autograd graph, and I call model.eval() to disable the training
  behavior of stochastic layers."*

---

## BUG 6 — le bug DANS LES DONNEES (le piege business, pas PyTorch)

- **Symptome** : meme avec tout le reste corrige, la val accuracy reste
  ~0 alors que la train accuracy est excellente. Contradiction apparente.
- **Cause** : les donnees sont TRIEES PAR CLASSE (300 premieres lignes =
  classe 0, 300 suivantes = classe 1). Le split 80/20 sans shuffle met donc
  presque toute la classe 1 dans le val set (et la classe 1 seulement).
  Le modele est evalue sur une distribution qu'il n'a jamais vue.
- **Fix** : melanger AVANT de splitter :
  ```python
  perm = torch.randperm(len(X))
  X, y = X[perm], y[perm]
  # puis le split
  ```
- **Phrase en anglais** : *"The data was sorted by class, so my 80/20 split
  leaked the class structure: the val set was a single class the model barely
  saw. Always shuffle before splitting."*
- **Lecon** : quand train est bon et val catastrophique, suspecte d'abord
  les DONNEES, pas le modele.

---

## LA VERSION SAINNE (pour verifier: val accuracy > 0.97)

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

N_PER_CLASS = 300
x0 = torch.randn(N_PER_CLASS, 2) + torch.tensor([2.0, 2.0])
x1 = torch.randn(N_PER_CLASS, 2) + torch.tensor([-2.0, -2.0])
X = torch.cat([x0, x1])
y = torch.cat([torch.zeros(N_PER_CLASS), torch.ones(N_PER_CLASS)]).long()

# BUG 6 fixe: shuffle avant le split
perm = torch.randperm(len(X))
X, y = X[perm], y[perm]

n_train = int(0.8 * len(X))
X_train, X_val = X[:n_train], X[n_train:]
y_train, y_val = y[:n_train], y[n_train:]      # BUG 1 fixe: deja des long

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 16)          # BUG 2 fixe: dans __init__
        self.head = nn.Linear(16, 2)
    def forward(self, x):
        return self.head(F.relu(self.hidden(x)))  # BUG 3 fixe: logits bruts

model = MLP()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

for epoch in range(200):
    model.train()
    logits = model(X_train)
    loss = F.cross_entropy(logits, y_train)
    optimizer.zero_grad(set_to_none=True)      # BUG 4 fixe
    loss.backward()
    optimizer.step()

model.eval()                                   # BUG 5 fixe
with torch.no_grad():
    acc = (model(X_val).argmax(-1) == y_val).float().mean()
print(f"val accuracy: {acc.item():.4f}")       # > 0.97
```

---

## LE TRIAGE EN 4 REFLEXES (a retenir pour l'entretien)

1. **"Let me read the error message carefully."** — 80% des crashs se
   debrouillent tout seuls.
2. **"Let me print the shapes."** — le reflexe universel devant tout bug.
3. **"Can the model overfit one single batch?"** — si non, le bug est dans le
   code, pas dans les donnees.
4. **"Do train and val come from the same distribution?"** — quand train
   est bon et val mauvais, suspecte les donnees d'abord.
