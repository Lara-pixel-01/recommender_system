from __future__ import annotations

import copy

import torch
from torch.utils.data import DataLoader

from recsys.data.datasets import PairDataset
from recsys.data.preprocess import RecData
from recsys.evaluation.retrieval_eval import evaluate_embedding_model
from recsys.models.baselines import BPRMF
from recsys.models.lightgcn import LightGCN, normalized_adjacency
from recsys.training.losses import bpr_loss
from recsys.utils import log


def train_bpr_model(model, data: RecData, cfg, device, name: str, eval_every: int = 2, max_eval_users: int = 2000):
    model.to(device)
    ds = PairDataset(data, with_negative=True, seed=cfg.get("seed", 0))
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history, best, best_state = [], -1.0, None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for u, i, j in dl:
            u, i, j = u.to(device), i.to(device), j.to(device)
            U, I = model.embeddings()
            loss = bpr_loss((U[u] * I[i]).sum(-1), (U[u] * I[j]).sum(-1))
            eu, ei, ej = model.reg_params(u, i, j)
            loss = loss + cfg.weight_decay * (eu.pow(2).sum() + ei.pow(2).sum() + ej.pow(2).sum()) / len(u)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(u)
        row = {"epoch": epoch, "loss": total / len(ds)}
        if epoch % eval_every == 0 or epoch == cfg.epochs:
            model.eval()
            with torch.no_grad():
                U, I = model.embeddings()
            m, _, _ = evaluate_embedding_model(U.cpu(), I.cpu(), data, "val", ks=(10,), max_users=max_eval_users)
            row["val_Recall@10"] = m["Recall@10"]
            if m["Recall@10"] > best:
                best, best_state = m["Recall@10"], copy.deepcopy(model.state_dict())
        history.append(row)
        log.info("[%s] epoch %d %s", name, epoch, {k: round(v, 4) for k, v in row.items() if k != "epoch"})
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def build_bpr(data: RecData, cfg) -> BPRMF:
    return BPRMF(data.n_users, data.n_items, cfg.emb_dim)


def build_lightgcn(data: RecData, cfg) -> LightGCN:
    return LightGCN(data.n_users, data.n_items, normalized_adjacency(data), cfg.emb_dim, cfg.lightgcn_layers)
