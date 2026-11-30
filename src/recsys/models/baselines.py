from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class Popularity:
    def __init__(self, item_pop: np.ndarray):
        self.scores = item_pop.astype(np.float32)

    def item_scores(self) -> np.ndarray:
        return self.scores


class BPRMF(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 64):
        super().__init__()
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user.weight, std=0.1)
        nn.init.normal_(self.item.weight, std=0.1)

    def embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.user.weight, self.item.weight

    def reg_params(self, u, i, j):
        return self.user(u), self.item(i), self.item(j)
