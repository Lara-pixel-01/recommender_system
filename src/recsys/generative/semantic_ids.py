from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans


def residual_kmeans(emb: np.ndarray, levels: int = 3, k: int = 32, seed: int = 0) -> np.ndarray:
    res = emb.astype(np.float64).copy()
    codes = np.zeros((len(emb), levels), dtype=np.int64)
    for l in range(levels):
        km = KMeans(n_clusters=min(k, len(emb)), n_init=4, random_state=seed + l).fit(res)
        codes[:, l] = km.labels_
        res = res - km.cluster_centers_[km.labels_]
    return codes


class SemanticIDs:
    def __init__(self, item_emb: np.ndarray | None, levels: int = 3, k: int = 32, seed: int = 0, codes: np.ndarray | None = None):
        if codes is not None:
            self._build(codes, levels, k)
            return
        n = item_emb.shape[0]
        emb = item_emb[1:] / (np.linalg.norm(item_emb[1:], axis=1, keepdims=True) + 1e-9)
        codes = residual_kmeans(emb, levels, k, seed)
        groups = defaultdict(list)
        for i, c in enumerate(map(tuple, codes)):
            groups[c].append(i + 1)
        dedup = np.zeros(n, dtype=np.int64)
        for members in groups.values():
            for j, item in enumerate(members):
                dedup[item] = j
        full = np.zeros((n, levels + 1), dtype=np.int64)
        full[1:, :levels] = codes
        full[:, levels] = dedup
        self._build(full, levels, k)

    def _build(self, full: np.ndarray, levels: int, k: int) -> None:
        self.levels, self.k = levels, k
        self.n_dedup = int(full[:, levels].max()) + 1
        self.codes = full
        self.offsets = [2 + l * k for l in range(levels)] + [2 + levels * k]
        self.vocab_size = 2 + levels * k + self.n_dedup
        self.tokens = self.codes + np.asarray(self.offsets)[None, :]
        self.tokens[0] = 0
        self.length = levels + 1
        self.lookup = {tuple(t): i for i, t in enumerate(self.tokens) if i > 0}
        self.collision_rate = float(np.mean(full[1:, levels] > 0))

    def level_tokens(self, level: int) -> np.ndarray:
        size = self.k if level < self.levels else self.n_dedup
        return np.arange(self.offsets[level], self.offsets[level] + size)


class Trie:
    def __init__(self, sids: SemanticIDs, items):
        self.children: dict[tuple, list[int]] = defaultdict(list)
        self.items = {}
        for i in items:
            t = tuple(int(x) for x in sids.tokens[i])
            for l in range(len(t)):
                if t[l] not in self.children[t[:l]]:
                    self.children[t[:l]].append(t[l])
            self.items[t] = int(i)

    def allowed(self, prefix: tuple) -> list[int]:
        return self.children.get(prefix, [])
