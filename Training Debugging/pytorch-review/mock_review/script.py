"""Distillation training script for a small student classifier.

This is the *mock review*: a realistic file, roughly the size of what you get
in a real review exercise. Nothing here is annotated - read it the way you
would read a colleague's pull request, write your findings down, then open
mock_review/ANSWERS.md.

Do NOT run it: it takes hours and needs a GPU. Reviewing code you cannot run
is part of the exercise.
"""

import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class Student(nn.Module):
    def __init__(self, in_dim=128, hidden=256, n_classes=10, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_dataset(split):
    """Provided by the data team: returns a Dataset of (features, labels)."""
    raise NotImplementedError(split)


def build_optimizer(model, lr, weight_decay):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.ndim <= 1:
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        weight_decay=weight_decay,
    )


def distillation_loss(student_logits, teacher_logits, targets, temperature, alpha):
    soft = F.log_softmax(student_logits / temperature, dim=-1)
    teacher = F.log_softmax(teacher_logits / temperature, dim=-1)
    kd = F.kl_div(soft, teacher, reduction="batchmean", log_target=True) * temperature
    ce = F.cross_entropy(student_logits, targets)
    return alpha * kd + (1 - alpha) * ce


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    for xb, yb in loader:
        logits = model(xb)
        correct += (logits.argmax(-1) == yb).sum().item()
        total += yb.numel()
    return correct / total


def train(args, student, teacher, train_loader, val_loader):
    device = torch.device("cuda")
    student.to(device)
    teacher.to(device)
    teacher.eval()

    optimizer = build_optimizer(student, args.lr, args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)

    best_acc = 0.0
    history = []
    for epoch in range(args.epochs):
        student.train()
        running = []
        for step, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=args.fp16):
                student_logits = student(xb)
                teacher_logits = teacher(xb)
                loss = distillation_loss(
                    student_logits, teacher_logits, yb, args.temperature, args.alpha
                )

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

            running.append(loss.item())

        val_acc = 0.0
        for xb, yb in val_loader:
            logits = student(xb.to(device))
            val_acc += (logits.argmax(-1) == yb.to(device)).sum().item()
        val_acc /= len(val_loader.dataset)

        history.append(
            {"epoch": epoch, "loss": sum(running) / len(running), "val_acc": val_acc}
        )
        print(json.dumps(history[-1]))

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student, os.path.join(args.out_dir, "best.pt"))

    with open(os.path.join(args.out_dir, "history.json"), "w") as handle:
        json.dump(history, handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--out-dir", default="runs/distill")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    student = Student()
    teacher = Student()
    teacher.load_state_dict(torch.load("checkpoints/teacher.pt", map_location="cpu"))
    train_loader = DataLoader(build_dataset("train"), batch_size=64, shuffle=True)
    val_loader = DataLoader(build_dataset("val"), batch_size=64, shuffle=True)
    train(args, student, teacher, train_loader, val_loader)


if __name__ == "__main__":
    main()
