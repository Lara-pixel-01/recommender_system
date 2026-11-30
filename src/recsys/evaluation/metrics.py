from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def rank_metrics(topk: np.ndarray, targets: list[set], ks=(10, 50, 200)) -> dict:
    out = {}
    n = len(targets)
    discounts = 1.0 / np.log2(np.arange(2, topk.shape[1] + 2))
    hits = np.array([[it in t for it in row] for row, t in zip(topk, targets)], dtype=np.float32)
    n_rel = np.array([len(t) for t in targets], dtype=np.float32)
    for k in ks:
        h = hits[:, :k]
        out[f"Recall@{k}"] = float((h.sum(1) / np.maximum(n_rel, 1)).mean())
        out[f"HitRate@{k}"] = float((h.sum(1) > 0).mean())
        dcg = (h * discounts[:k]).sum(1)
        idcg = np.array([discounts[: int(min(r, k))].sum() for r in n_rel])
        out[f"NDCG@{k}"] = float((dcg / np.maximum(idcg, 1e-9)).mean())
    first = np.where(hits.any(1), hits.argmax(1) + 1, np.inf)
    out["MRR"] = float(np.mean(1.0 / first))
    out["n_users"] = n
    return out


def coverage(rec_lists: np.ndarray, n_candidate_items: int) -> float:
    return float(len(np.unique(rec_lists)) / n_candidate_items)


def novelty(rec_lists: np.ndarray, item_pop: np.ndarray) -> float:
    p = (item_pop + 1) / (item_pop.sum() + len(item_pop))
    return float(np.mean(-np.log2(p[rec_lists])))


def long_tail_share(rec_lists: np.ndarray, item_pop: np.ndarray, head_fraction: float = 0.2) -> float:
    seen = np.where(item_pop > 0)[0]
    head = set(seen[np.argsort(-item_pop[seen])][: int(len(seen) * head_fraction)].tolist())
    flat = rec_lists.ravel()
    return float(np.mean([i not in head for i in flat]))


def intra_list_diversity(rec_lists: np.ndarray, item_vecs: np.ndarray) -> float:
    vals = []
    for row in rec_lists:
        v = item_vecs[row]
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        sim = v @ v.T
        k = len(row)
        vals.append(1 - (sim.sum() - k) / (k * (k - 1)))
    return float(np.mean(vals))


def beyond_accuracy(rec_lists: np.ndarray, item_pop: np.ndarray, n_candidate_items: int,
                    item_vecs: np.ndarray | None = None) -> dict:
    out = {
        "Coverage": coverage(rec_lists, n_candidate_items),
        "Novelty": novelty(rec_lists, item_pop),
        "LongTailShare": long_tail_share(rec_lists, item_pop),
    }
    if item_vecs is not None:
        out["ILD"] = intra_list_diversity(rec_lists, item_vecs)
    return out


def classification_metrics(y_true, y_prob, prefix: str) -> dict:
    y_true, y_prob = np.asarray(y_true), np.clip(np.asarray(y_prob), 1e-7, 1 - 1e-7)
    if len(np.unique(y_true)) < 2:
        return {}
    return {f"{prefix}_AUC": float(roc_auc_score(y_true, y_prob)), f"{prefix}_LogLoss": float(log_loss(y_true, y_prob))}
