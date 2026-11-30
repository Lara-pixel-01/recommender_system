from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from recsys.data.preprocess import RecData


def normalized_adjacency(data: RecData) -> torch.Tensor:
    nu, ni = data.n_users, data.n_items
    rows, cols = [], []
    for u, seq in data.train_seq.items():
        for i in set(seq):
            rows.append(u)
            cols.append(nu + i)
    r = np.array(rows + cols)
    c = np.array(cols + rows)
    n = nu + ni
    deg = np.bincount(r, minlength=n).astype(np.float32)
    d_inv_sqrt = np.where(deg > 0, deg ** -0.5, 0.0)
    vals = d_inv_sqrt[r] * d_inv_sqrt[c]
    idx = torch.tensor(np.vstack([r, c]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=torch.float32), (n, n)).coalesce()


class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, adj: torch.Tensor, dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.emb = nn.Embedding(n_users + n_items, dim)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.register_buffer("adj", adj)

    def propagate(self) -> torch.Tensor:
        x = self.emb.weight
        layers = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.adj, x)
            layers.append(x)
        return torch.stack(layers).mean(0)

    def embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.propagate()
        return out[: self.n_users], out[self.n_users:]

    def reg_params(self, u, i, j):
        return self.emb(u), self.emb(self.n_users + i), self.emb(self.n_users + j)
