from __future__ import annotations

import numpy as np


def mmr(candidates: np.ndarray, relevance: np.ndarray, item_vecs: np.ndarray, k: int, lam: float = 0.8) -> np.ndarray:
    if lam >= 1.0 or len(candidates) <= k:
        return candidates[np.argsort(-relevance)[:k]]

    
    rel = (relevance - relevance.min()) / (np.ptp(relevance) + 1e-9)
    v = item_vecs[candidates]
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    sim = v @ v.T
    selected = [int(np.argmax(rel))]
    max_sim = sim[selected[0]].copy()
    available = np.ones(len(candidates), dtype=bool)
    available[selected[0]] = False
    while len(selected) < k:
        score = lam * rel - (1 - lam) * max_sim
        score[~available] = -np.inf
        nxt = int(np.argmax(score))
        selected.append(nxt)
        available[nxt] = False
        max_sim = np.maximum(max_sim, sim[nxt])
    return candidates[selected]


def apply_filters(candidates: np.ndarray, exclude: set) -> np.ndarray:
    if not exclude:
        return candidates
    return np.array([c for c in candidates if c not in exclude], dtype=candidates.dtype)
