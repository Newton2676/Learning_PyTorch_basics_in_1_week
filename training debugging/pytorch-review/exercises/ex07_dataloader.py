"""Exercise 7 - the data pipeline.

Find and fix the bugs, then run:  python check.py ex07

A next-token-prediction dataset over variable-length sentences, its padding
collate function, and the loader factory. Runs fine with num_workers=0 on the
author's laptop.

Spec
----
LMDataset(sentences)
    len() == number of sentences. Item i is (inputs, labels) with
    inputs = sentence[:-1] and labels = sentence[1:] (next-token shift).

pad_collate(batch, pad_id=0, ignore_index=-100)
    Right-pad to the longest sequence in the batch. Inputs are padded with
    pad_id, labels with ignore_index, so that a loss with ignore_index=-100
    does not train on padding.

build_loader(dataset, batch_size=2, shuffle=True, seed=0)
    A DataLoader that is safe to use with num_workers > 0 on every platform,
    and whose shuffling is reproducible from `seed`.
"""

import torch
from torch.utils.data import DataLoader, Dataset


class LMDataset(Dataset):
    def __init__(self, sentences):
        self.sentences = [list(s) for s in sentences]

    def __len__(self):
        return len(self.sentences) - 1

    def __getitem__(self, i):
        s = self.sentences[i]
        return (
            torch.tensor(s[:-1], dtype=torch.long),
            torch.tensor(s[:-1], dtype=torch.long),
        )


def pad_collate(batch, pad_id=0, ignore_index=-100):
    inputs, labels = zip(*batch)
    t = max(x.numel() for x in inputs)
    x = torch.full((len(inputs), t), pad_id, dtype=torch.long)
    y = torch.full((len(labels), t), pad_id, dtype=torch.long)
    for i, (xi, yi) in enumerate(zip(inputs, labels)):
        x[i, : xi.numel()] = xi
        y[i, : yi.numel()] = yi
    return x, y


def build_loader(dataset, batch_size=2, shuffle=True, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: pad_collate(b),
        generator=gen,
    )
