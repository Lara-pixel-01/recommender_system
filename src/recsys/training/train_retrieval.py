from __future__ import annotations

import copy

import numpy as np
import torch
from torch.utils.data import DataLoader

from recsys.data.datasets import PairDataset, SequenceChunkDataset
from recsys.data.preprocess import RecData
from recsys.evaluation.retrieval_eval import evaluate_two_tower
from recsys.models.two_tower import ItemTower, ProfileUserTower, SequenceUserTower, TwoTower
from recsys.training.losses import in_batch_softmax_loss, log_q_from_counts
from recsys.utils import log


def build_two_tower(data: RecData, text_emb: np.ndarray | None, rcfg, mode: str, use_text: bool | None = None) -> TwoTower:
    use_text = rcfg.use_text if use_text is None else use_text
    item_tower = ItemTower(
        data.n_items, torch.as_tensor(data.genres), torch.as_tensor(data.year_bucket),
        torch.as_tensor(text_emb) if (use_text and text_emb is not None) else None,
        dim=rcfg.emb_dim, id_dropout=rcfg.item_id_dropout,
    )
    item_tower.set_cold_items(data.cold_items)
    if mode == "profile":
        user_tower = ProfileUserTower(data.n_users, rcfg.emb_dim)
    else:
        s = rcfg.sequence
        user_tower = SequenceUserTower(item_tower, start_token=data.n_items, max_len=s.max_len, d_model=s.d_model,
                                    n_layers=s.n_layers, n_heads=s.n_heads, dropout=s.dropout,
                                    out_dim=rcfg.emb_dim, demo_dropout=s.demo_dropout)
    return TwoTower(item_tower, user_tower, mode)


def train_two_tower(model: TwoTower, data: RecData, rcfg, device, name: str, eval_every: int = 2, max_eval_users: int = 2000, seed: int = 0):
    model.to(device)
    mode = model.mode
    tcfg = rcfg.profile if mode == "profile" else rcfg.sequence
    log_q = log_q_from_counts(data.item_pop).to(device) if rcfg.logq_correction else None
    if mode == "profile":
        ds = PairDataset(data, seed=seed)
    else:
        ds = SequenceChunkDataset(data, tcfg.max_len, start_token=data.n_items)
    dl = DataLoader(ds, batch_size=tcfg.batch_size, shuffle=True, num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=1e-5)
    history, best, best_state = [], -1.0, None
    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in dl:
            if mode == "profile":
                u, i = (x.to(device) for x in batch)
                demo = torch.stack([torch.as_tensor(data.gender)[u.cpu()], torch.as_tensor(data.age)[u.cpu()],
                                    torch.as_tensor(data.occupation)[u.cpu()]], 1).to(device)
                uv = model.user_tower(u, demo)
                iv = model.item_tower(i)
                loss = in_batch_softmax_loss(uv, iv, i, rcfg.temperature, log_q)
            else:
                seq, tgt, demo = (x.to(device) for x in batch)
                uv_all = model.user_tower(seq, demo)
                valid = tgt > 0
                uv, items = uv_all[valid], tgt[valid]
                iv = model.item_tower(items)
                loss = in_batch_softmax_loss(uv, iv, items, rcfg.temperature, log_q)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item()
            n += 1
        row = {"epoch": epoch, "loss": total / max(n, 1)}
        if epoch % eval_every == 0 or epoch == tcfg.epochs:
            m, _, _ = evaluate_two_tower(model, data, "val", device, ks=(10,), max_users=max_eval_users)
            row["val_Recall@10"] = m["Recall@10"]
            if m["Recall@10"] > best:
                best, best_state = m["Recall@10"], copy.deepcopy(model.state_dict())
        history.append(row)
        log.info("[%s] epoch %d %s", name, epoch, {k: round(v, 4) for k, v in row.items() if k != "epoch"})
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
