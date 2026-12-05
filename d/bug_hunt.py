# =============================================================================
#  BUG HUNT — exercice de debug PyTorch (format annonce par l'entretien)
# =============================================================================
#  LA MISSION (lis ceci comme un brief de travail reel):
#  "Ce script devrais entrainer un petit classifieur 2 classes et atteindre
#   plus de 90% de val accuracy en 200 epochs. Il ne marche pas.
#   Trouve et corrige TOUS les problemes. La doc PyTorch est autorisee."
#
#  REGLES DU JEU (les memes qu'en entretien):
#   - doc autorisee (pytorch.org), AUCUN LLM pour te donner les reponses
#   - parle a voix haute en anglais pendant que tu cherches: narrate ton triage
#   - note pour chaque bug: le SYMPTOME, la CAUSE, le FIX
#   - certains bugs font crasher, d'autres sont SILENCIEUX (les pires)
#   - le fichier SOLUTIONS.md n'ouvre qu'a la fin, ou si tu bloques 15 min
#
#  L'ORDRE DE TRIAGE A DEVOILER A VOIX HAUTE (c'est le vrai livrable):
#   1. "Let me run it and read the error message carefully."
#   2. "Let me print the shapes."
#   3. "Is the loss plausible? Can the model overfit one batch?"
#   4. "Do my train and val sets actually come from the same distribution?"
# =============================================================================

import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

# -----------------------------------------------------------------------------
# Donnees synthetiques: 2 nuages gaussiens, 2 classes, parfaitement separables
# -----------------------------------------------------------------------------

N_PER_CLASS = 300
x0 = torch.randn(N_PER_CLASS, 2) + torch.tensor([2.0, 2.0])
x1 = torch.randn(N_PER_CLASS, 2) + torch.tensor([-2.0, -2.0])
X = torch.cat([x0, x1])                       # (600, 2)
y = torch.cat([torch.zeros(N_PER_CLASS),
               torch.ones(N_PER_CLASS)])

# BUG HUNT: quelque part en dessous, il y a (au moins) 6 bugs.
# Bonne chasse.

# --- split train / val -------------------------------------------------------
n_train = int(0.8 * len(X))
X_train, X_val = X[:n_train], X[n_train:]
y_train, y_val = y[:n_train], y[n_train:]

# BUG 1 (le piege du jour): les cibles doivent etre des entiers (Long)
y_train = torch.tensor(y_train, dtype=torch.float)
y_val = torch.tensor(y_val, dtype=torch.float)

# --- le modele ----------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(16, 2)

    def forward(self, x):
        # BUG 2: une couche creee DANS forward est re-creee a chaque appel:
        # ses poids sont aleatoires, jamais entraines, jamais dans .parameters()
        hidden = nn.Linear(2, 16)(x)
        hidden = F.relu(hidden)
        # BUG 3: cross_entropy attend des LOGITS, pas des probabilites
        hidden = F.softmax(self.head(hidden), dim=-1)
        return hidden

model = MLP()

# --- la boucle de training ----------------------------------------------------

optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

for epoch in range(200):
    model.train()
    logits = model(X_train)
    # BUG 4: sans zero_grad, les gradients s'accumulent d'un step a l'autre
    loss = F.cross_entropy(logits, y_train)
    loss.backward()
    optimizer.step()

# --- l'evaluation finale -------------------------------------------------------

for _ in range(1):
    # BUG 5: en evaluation propre on coupe le graph (no_grad) et on
    # passe le modele en mode eval — ici ni l'un ni l'autre
    out = model(X_val)
    pred = out.argmax(dim=-1)
    acc = (pred == y_val).float().mean()
    print(f"val accuracy: {acc.item():.4f}   (cible: > 0.90)")
    print(f"train loss finale: {loss.item():.4f}")

# =============================================================================
#  CHECKLIST DE FIN DE CHASSE (reponds pour chaque bug, en anglais):
#   1. Quels bugs CRASHENT et lesquels sont SILENCIEUX ?
#   2. Pour chaque bug silencieux: quel etait le SYMPTOME observe ?
#      (loss plateauee ? accuracy ~0.5 ? accuracy ~0 ? val incomprehensible ?)
#   3. Lequel etait le plus dur a trouver, et pourquoi ?
#   4. Bonus: il y a un bug DANS LES DONNEES (pas dans le modele).
#      L'as-tu vu avant la fin ?
# =============================================================================
