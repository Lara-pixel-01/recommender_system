from __future__ import annotations

import numpy as np

from recsys.classic.models import ItemKNN, history_matrix
from recsys.data.preprocess import GENRES, RecData


class GenrePopular:
    name = "Heuristic: popular in your genres"

    def __init__(self, window: int = 20):
        self.window = window

    def fit(self, data: RecData) -> "GenrePopular":
        self.genres = data.genres
        self.logpop = np.log1p(data.item_pop).astype(np.float32)
        return self

    def score(self, users, histories) -> np.ndarray:
        out = np.zeros((len(histories), len(self.logpop)), dtype=np.float32)
        for r, h in enumerate(histories):
            h = h[-self.window:]
            if not h:
                out[r] = self.logpop
                continue
            affinity = self.genres[h].mean(0)
            match = self.genres @ affinity / np.maximum(self.genres.sum(1), 1)
            out[r] = match * self.logpop
        return out


class CoWatched:
    name = "Heuristic: frequently watched together"

    def __init__(self, window: int = 5, last_n: int = 3):
        self.window, self.last_n = window, last_n

    def fit(self, data: RecData) -> "CoWatched":
        n = data.n_items
        C = np.zeros((n, n), dtype=np.float32)
        for seq in data.train_seq.values():
            s = np.asarray(seq)
            for d in range(1, self.window + 1):
                if len(s) > d:
                    np.add.at(C, (s[:-d], s[d:]), 1.0)
        C = C + C.T
        np.fill_diagonal(C, 0.0)
        self.C = C
        return self

    def score(self, users, histories) -> np.ndarray:
        out = np.zeros((len(histories), self.C.shape[0]), dtype=np.float32)
        for r, h in enumerate(histories):
            for age, item in enumerate(reversed(h[-self.last_n:])):
                out[r] += (0.5 ** age) * self.C[item]
        return out


class BecauseYouWatched:
    name = "Heuristic: because you watched <last movie>"

    def __init__(self, item_knn: ItemKNN):
        self.knn = item_knn

    def fit(self, data: RecData) -> "BecauseYouWatched":
        return self

    def score(self, users, histories) -> np.ndarray:
        last = [h[-1:] for h in histories]
        return np.asarray(history_matrix(last, self.knn.S.shape[0]) @ self.knn.S, dtype=np.float32)


def recently_viewed(history: list[int], k: int = 10) -> list[int]:
    seen, out = set(), []
    for i in reversed(history):
        if i not in seen:
            out.append(i)
            seen.add(i)
        if len(out) == k:
            break
    return out


class SafetyFilter:
    KIDS = ["Children's", "Animation"]
    ADULT = ["Horror", "Thriller", "Film-Noir", "Crime", "War"]

    def __init__(self, data: RecData, context_len: int = 1, blocklist: list[int] | None = None):
        g = data.genres
        self.kids_item = g[:, [GENRES.index(x) for x in self.KIDS]].sum(1) > 0
        self.adult_item = g[:, [GENRES.index(x) for x in self.ADULT]].sum(1) > 0
        self.context_len = context_len
        self.blocklist = np.asarray(blocklist or [], dtype=np.int64)

    def is_kids_context(self, history: list[int]) -> bool:
        return bool(history) and bool(self.kids_item[history[-self.context_len:]].all())

    def apply(self, scores: np.ndarray, histories: list[list[int]]) -> np.ndarray:
        scores = scores.copy()
        if len(self.blocklist):
            scores[:, self.blocklist] = -np.inf
        for r, h in enumerate(histories):
            if self.is_kids_context(h):
                scores[r, self.adult_item] = -np.inf
        return scores
