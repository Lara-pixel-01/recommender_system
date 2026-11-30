from __future__ import annotations

import numpy as np

from recsys.data.preprocess import AGE_LABELS, RecData


def group_metrics(topk: np.ndarray, users: list[int], data: RecData, split: str = "test", k: int = 10) -> dict:
    target = data.test if split == "test" else data.val
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    hits = np.array([[it == target[u][0] for it in row[:k]] for row, u in zip(topk, users)], dtype=float)
    ndcg = (hits * discounts).sum(1)
    out = {"gender": {}, "age": {}}
    users = np.array(users)
    for code, name in [(1, "F"), (2, "M")]:
        m = data.gender[users] == code
        if m.any():
            out["gender"][name] = {"NDCG@10": float(ndcg[m].mean()), "HitRate@10": float(hits[m].max(1).mean()), "n": int(m.sum())}
    for code, name in enumerate(AGE_LABELS, start=1):
        m = data.age[users] == code
        if m.any():
            out["age"][name] = {"NDCG@10": float(ndcg[m].mean()), "HitRate@10": float(hits[m].max(1).mean()), "n": int(m.sum())}
    g = [v["NDCG@10"] for v in out["gender"].values()]
    out["gender_gap_NDCG@10"] = float(max(g) - min(g)) if len(g) > 1 else 0.0
    a = [v["NDCG@10"] for v in out["age"].values() if v["n"] >= 20]
    out["age_gap_NDCG@10"] = float(max(a) - min(a)) if len(a) > 1 else 0.0
    return out


def popularity_bias(topk: np.ndarray, data: RecData, k: int = 10, head_fraction: float = 0.2) -> dict:
    pop = data.item_pop
    seen = np.where(pop > 0)[0]
    head = set(seen[np.argsort(-pop[seen])][: int(len(seen) * head_fraction)].tolist())
    rec_head = float(np.mean([i in head for i in topk[:, :k].ravel()]))
    hist_items = np.concatenate([np.asarray(s) for s in data.train_seq.values()])
    data_head = float(np.mean([i in head for i in hist_items]))
    return {
        "head_share_in_recommendations": rec_head,
        "head_share_in_user_history": data_head,
        "popularity_lift": rec_head / max(data_head, 1e-9),
    }
