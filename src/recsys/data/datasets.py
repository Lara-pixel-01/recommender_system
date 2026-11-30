from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from recsys.data.preprocess import RecData


def pad_right(seq: list[int], length: int, value: int = 0) -> list[int]:
    seq = seq[-length:]
    return seq + [value] * (length - len(seq))


class PairDataset(Dataset):
    def __init__(self, data: RecData, with_negative: bool = False, seed: int = 0):
        users, items = [], []
        for u, seq in data.train_seq.items():
            users.extend([u] * len(seq))
            items.extend(seq)
        self.users = np.asarray(users, dtype=np.int64)
        self.items = np.asarray(items, dtype=np.int64)
        self.with_negative = with_negative
        self.warm = data.warm_items
        self.seen = {u: set(s) for u, s in data.train_seq.items()} if with_negative else None
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int):
        u, i = self.users[idx], self.items[idx]
        if not self.with_negative:
            return u, i
        while True:
            j = self.warm[self.rng.integers(len(self.warm))]
            if j not in self.seen[u]:
                return u, i, j


class SequenceChunkDataset(Dataset):
    def __init__(self, data: RecData, max_len: int, start_token: int):
        self.chunks = []
        for u, seq in data.train_seq.items():
            full_in = [start_token] + seq[:-1]
            n = len(seq)
            b = n
            while b > 0:
                a = max(0, b - max_len)
                self.chunks.append((u, full_in[a:b], seq[a:b]))
                b = a
        self.max_len = max_len
        self.gender, self.age, self.occ = data.gender, data.age, data.occupation

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int):
        u, inp, tgt = self.chunks[idx]
        return (
            torch.tensor(pad_right(inp, self.max_len)),
            torch.tensor(pad_right(tgt, self.max_len)),
            torch.tensor([self.gender[u], self.age[u], self.occ[u]]),
        )


def sequence_input(history: list[int], max_len: int, start_token: int) -> tuple[list[int], int]:
    inp = ([start_token] + list(history))[-max_len:]
    return pad_right(inp, max_len), len(inp) - 1
