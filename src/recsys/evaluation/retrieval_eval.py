from __future__ import annotations

import numpy as np
import torch

from recsys.data.datasets import sequence_input
from recsys.data.preprocess import RecData, eval_history
from recsys.evaluation.metrics import rank_metrics


def topk_from_scores(score_fn, users: list[int], data: RecData, histories: dict, k: int, candidate_mask: np.ndarray, batch: int = 512) -> np.ndarray:
    out = []
    cand = torch.as_tensor(candidate_mask)
    for s in range(0, len(users), batch):
        bu = users[s:s + batch]
        scores = score_fn(bu).float().cpu()
        scores[:, ~cand] = -torch.inf
        for r, u in enumerate(bu):
            scores[r, histories[u]] = -torch.inf
        out.append(torch.topk(scores, k, dim=1).indices.numpy())
    return np.concatenate(out)


def warm_candidates(data: RecData) -> np.ndarray:
    mask = np.zeros(data.n_items, dtype=bool)
    mask[data.warm_items] = True
    return mask


def eval_users(data: RecData, split: str, max_users: int | None = None, seed: int = 0) -> list[int]:
    users = sorted((data.test if split == "test" else data.val).keys())
    if max_users and len(users) > max_users:
        users = sorted(np.random.default_rng(seed).choice(users, max_users, replace=False).tolist())
    return users


def evaluate_embedding_model(user_vecs: torch.Tensor, item_vecs: torch.Tensor, data: RecData, split: str, ks=(10, 50, 200), max_users=None) -> tuple[dict, np.ndarray, list[int]]:
    users = eval_users(data, split, max_users)
    hist = {u: eval_history(data, u, split) for u in users}
    target = data.test if split == "test" else data.val
    fn = lambda bu: user_vecs[torch.as_tensor(bu)] @ item_vecs.T
    topk = topk_from_scores(fn, users, data, hist, max(ks), warm_candidates(data))
    return rank_metrics(topk, [{target[u][0]} for u in users], ks), topk, users


def evaluate_scores(item_scores: np.ndarray, data: RecData, split: str, ks=(10, 50, 200), max_users=None):
    users = eval_users(data, split, max_users)
    hist = {u: eval_history(data, u, split) for u in users}
    target = data.test if split == "test" else data.val
    s = torch.as_tensor(item_scores, dtype=torch.float32)
    fn = lambda bu: s.unsqueeze(0).expand(len(bu), -1).clone()
    topk = topk_from_scores(fn, users, data, hist, max(ks), warm_candidates(data))
    return rank_metrics(topk, [{target[u][0]} for u in users], ks), topk, users


@torch.no_grad()
def sequence_user_vectors(model, data: RecData, users: list[int], histories: dict, device, batch: int = 512, use_demo: bool = True) -> torch.Tensor:
    tower = model.user_tower
    model.eval()
    vecs = []
    for s in range(0, len(users), batch):
        bu = users[s:s + batch]
        seqs, last = zip(*[sequence_input(histories[u], tower.max_len, tower.start_token) for u in bu])
        demo = torch.tensor([[data.gender[u], data.age[u], data.occupation[u]] for u in bu]) if use_demo \
            else torch.zeros(len(bu), 3, dtype=torch.long)
        v = tower.encode_last(torch.tensor(seqs, device=device), demo.to(device), torch.tensor(last, device=device))
        vecs.append(v.cpu())
    return torch.cat(vecs)


@torch.no_grad()
def profile_user_vectors(model, data: RecData, users: list[int], device) -> torch.Tensor:
    model.eval()
    u = torch.tensor(users, device=device)
    demo = torch.tensor([[data.gender[x], data.age[x], data.occupation[x]] for x in users], device=device)
    return model.user_tower(u, demo).cpu()


def evaluate_two_tower(model, data: RecData, split: str, device, ks=(10, 50, 200), max_users=None):
    users = eval_users(data, split, max_users)
    hist = {u: eval_history(data, u, split) for u in users}
    target = data.test if split == "test" else data.val
    item_vecs = model.all_item_vectors(data.n_items, device).cpu()
    if model.mode == "sequence":
        uv = sequence_user_vectors(model, data, users, hist, device)
    else:
        uv = profile_user_vectors(model, data, users, device)
    lookup = {u: r for r, u in enumerate(users)}
    fn = lambda bu: uv[[lookup[u] for u in bu]] @ item_vecs.T
    topk = topk_from_scores(fn, users, data, hist, max(ks), warm_candidates(data))
    return rank_metrics(topk, [{target[u][0]} for u in users], ks), topk, users


def evaluate_cold_start(model, data: RecData, device, ks=(10, 50), max_users=None, use_ids: bool = True) -> dict:
    users = sorted(data.cold_test.keys())
    if max_users and len(users) > max_users:
        users = sorted(np.random.default_rng(0).choice(users, max_users, replace=False).tolist())
    if not users:
        return {}
    hist = {u: list(data.train_seq[u]) + [data.val[u][0], data.test[u][0]] for u in users}
    item_vecs = model.all_item_vectors(data.n_items, device).cpu()
    if model.mode == "sequence":
        uv = sequence_user_vectors(model, data, users, hist, device)
    else:
        uv = profile_user_vectors(model, data, users, device)
    cand = np.zeros(data.n_items, dtype=bool)
    cand[data.cold_items] = True
    lookup = {u: r for r, u in enumerate(users)}
    fn = lambda bu: uv[[lookup[u] for u in bu]] @ item_vecs.T
    k = min(max(ks), int(cand.sum()))
    topk = topk_from_scores(fn, users, data, {u: [] for u in users}, k, cand)
    res = rank_metrics(topk, [set(data.cold_test[u]) for u in users], [x for x in ks if x <= k])
    res["random_Recall@10"] = 10 / cand.sum()
    
    return res
