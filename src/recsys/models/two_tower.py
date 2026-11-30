from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ItemTower(nn.Module):
    def __init__(self, n_items: int, genres: torch.Tensor, year_bucket: torch.Tensor, text_emb: torch.Tensor | None, dim: int = 64, id_dropout: float = 0.1, use_id: bool = True, hidden: int = 128):
        super().__init__()
        self.use_id, self.id_dropout = use_id, id_dropout
        self.register_buffer("genres", genres.float())
        self.register_buffer("year_bucket", year_bucket.long())
        self.register_buffer("cold_mask", torch.zeros(n_items, dtype=torch.bool))
        self.id_emb = nn.Embedding(n_items, dim, padding_idx=0)
        self.genre_proj = nn.Linear(genres.shape[1], 32)
        self.year_emb = nn.Embedding(int(year_bucket.max()) + 2, 8)
        in_dim = (dim if use_id else 0) + 32 + 8
        if text_emb is not None:
            self.register_buffer("text", text_emb.float())
            self.text_proj = nn.Linear(text_emb.shape[1], 64)
            in_dim += 64
        else:
            self.text = None
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def set_cold_items(self, cold_items) -> None:
        self.cold_mask[torch.as_tensor(cold_items, dtype=torch.long)] = True


    def forward(self, items: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.use_id:
            e = self.id_emb(items)
            drop = self.cold_mask[items]
            if self.training and self.id_dropout > 0:
                drop = drop | (torch.rand(items.shape, device=items.device) < self.id_dropout)
            parts.append(e.masked_fill(drop.unsqueeze(-1), 0.0))
        parts.append(self.genre_proj(self.genres[items]))
        parts.append(self.year_emb(self.year_bucket[items]))
        if self.text is not None:
            parts.append(self.text_proj(self.text[items]))
        return F.normalize(self.mlp(torch.cat(parts, -1)), dim=-1)


class DemographicsEncoder(nn.Module):
    def __init__(self, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.g, self.a, self.o = nn.Embedding(3, 8), nn.Embedding(8, 8), nn.Embedding(22, 16)
        self.proj = nn.Linear(32, out_dim)
        self.dropout = dropout

    def forward(self, demo: torch.Tensor) -> torch.Tensor:
        if self.training and self.dropout > 0:
            keep = (torch.rand(demo.shape[0], 1, device=demo.device) >= self.dropout).long()
            demo = demo * keep
        x = torch.cat([self.g(demo[:, 0]), self.a(demo[:, 1]), self.o(demo[:, 2])], -1)
        return self.proj(x)


class ProfileUserTower(nn.Module):
    def __init__(self, n_users: int, dim: int = 64, hidden: int = 128):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.demo = DemographicsEncoder(32)
        self.mlp = nn.Sequential(nn.Linear(dim + 32, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, users: torch.Tensor, demo: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.user_emb(users), self.demo(demo)], -1)
        return F.normalize(self.mlp(x), dim=-1)


class SequenceUserTower(nn.Module):
    def __init__(self, item_tower: ItemTower, start_token: int, max_len: int = 50, d_model: int = 64, n_layers: int = 2, n_heads: int = 2, dropout: float = 0.2, out_dim: int = 64, demo_dropout: float = 0.3):
        super().__init__()
        self.item_tower, self.start_token, self.max_len = item_tower, start_token, max_len
        self.in_proj = nn.Linear(item_tower.mlp[-1].out_features, d_model)
        self.start = nn.Parameter(torch.randn(d_model) * 0.02)
        self.pos = nn.Embedding(max_len, d_model)
        self.demo = DemographicsEncoder(d_model, dropout=demo_dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, out_dim)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1))



    def embed_tokens(self, seq: torch.Tensor) -> torch.Tensor:
        is_start = seq == self.start_token
        is_pad = seq == 0
        safe = seq.masked_fill(is_start, 0)
        x = self.in_proj(self.item_tower(safe))
        x = torch.where(is_start.unsqueeze(-1), self.start.expand_as(x), x)
        return x.masked_fill(is_pad.unsqueeze(-1), 0.0)

    def forward(self, seq: torch.Tensor, demo: torch.Tensor) -> torch.Tensor:
        T = seq.shape[1]
        x = self.embed_tokens(seq) + self.pos(torch.arange(T, device=seq.device)) + self.demo(demo).unsqueeze(1)
        x = self.encoder(self.drop(x), mask=self.causal[:T, :T])
        return F.normalize(self.out(self.norm(x)), dim=-1)

    def encode_last(self, seq: torch.Tensor, demo: torch.Tensor, last_pos: torch.Tensor) -> torch.Tensor:
        out = self.forward(seq, demo)
        return out[torch.arange(len(seq), device=seq.device), last_pos]


class TwoTower(nn.Module):
    def __init__(self, item_tower: ItemTower, user_tower: nn.Module, mode: str):
        super().__init__()
        assert mode in ("profile", "sequence")
        self.item_tower, self.user_tower, self.mode = item_tower, user_tower, mode


    @torch.no_grad()
    def all_item_vectors(self, n_items: int, device=None) -> torch.Tensor:
        self.eval()
        idx = torch.arange(n_items, device=device)
        return torch.cat([self.item_tower(chunk) for chunk in idx.split(4096)])
