from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.data.preprocess import RecData


def interaction_matrix(data: RecData) -> sp.csr_matrix:
    rows, cols = [], []
    for u, seq in data.train_seq.items():
        items = list(set(seq))
        rows += [u] * len(items)
        cols += items
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(data.n_users, data.n_items))


def history_matrix(histories: list[list[int]], n_items: int, weights: str = "binary", window: int = 50, decay: float = 0.95) -> sp.csr_matrix:
    rows, cols, vals = [], [], []
    for r, h in enumerate(histories):
        if weights == "recency":
            h = h[-window:]
            w = decay ** np.arange(len(h))[::-1]
        else:
            h = list(set(h))
            w = np.ones(len(h))
        rows += [r] * len(h)
        cols += list(h)
        vals += list(w)
    m = sp.csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(len(histories), n_items))
    m.sum_duplicates()
    return m


def zscore_rows(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


class ContentBased:
    name = "Content-based (TF-IDF)"

    def __init__(self, genre_weight: int = 3, window: int = 50):
        self.genre_weight, self.window = genre_weight, window

    def fit(self, data: RecData) -> "ContentBased":
        docs = [""]
        for i in range(1, data.n_items):
            title = str(data.titles[i]).rsplit("(", 1)[0]
            genres = " ".join(("genre_" + g.replace("'", "").replace("-", "")) for g in str(data.genre_str[i]).split("|"))
            docs.append(title + " " + " ".join([genres] * self.genre_weight))
        self.vectorizer = TfidfVectorizer(lowercase=True, sublinear_tf=True, token_pattern=r"(?u)\b\w\w+\b")
        self.item_vecs = normalize(self.vectorizer.fit_transform(docs)).tocsr()   # (n_items, vocab)
        self.n_items = data.n_items
        return self

    def score(self, users, histories) -> np.ndarray:
        H = history_matrix(histories, self.n_items, "recency", self.window)
        profile = normalize(H @ self.item_vecs)
        return np.asarray((profile @ self.item_vecs.T).todense(), dtype=np.float32)


class ItemKNN:
    name = "Item-based CF (item-kNN)"

    def __init__(self, k: int = 100, shrink: float = 10.0):
        self.k, self.shrink = k, shrink

    def fit(self, data: RecData) -> "ItemKNN":
        X = interaction_matrix(data)
        counts = np.asarray(X.sum(0)).ravel()
        co = (X.T @ X).toarray().astype(np.float32)
        norm = np.sqrt(np.outer(counts, counts)) + self.shrink
        S = np.divide(co, norm, out=np.zeros_like(co), where=norm > 0)
        np.fill_diagonal(S, 0.0)
        if self.k and self.k < S.shape[1]:
            thresh = -np.partition(-S, self.k, axis=0)[self.k]
            S[S < thresh[None, :]] = 0.0
        self.S = S
        self.n_items = data.n_items
        return self

    def score(self, users, histories) -> np.ndarray:
        H = history_matrix(histories, self.n_items, "binary")
        return np.asarray(H @ self.S, dtype=np.float32)


class UserKNN:
    name = "User-based CF (user-kNN)"

    def __init__(self, k: int = 50):
        self.k = k

    def fit(self, data: RecData) -> "UserKNN":
        self.X = interaction_matrix(data)
        self.Xn = normalize(self.X)
        self.n_items = data.n_items
        return self

    def score(self, users, histories) -> np.ndarray:
        H = normalize(history_matrix(histories, self.n_items, "binary"))
        sims = np.asarray((H @ self.Xn.T).todense(), dtype=np.float32)
        for r, u in enumerate(users):
            if u is not None and 0 <= u < sims.shape[1]:
                sims[r, u] = 0.0
        k = min(self.k, sims.shape[1] - 1)
        thresh = -np.partition(-sims, k, axis=1)[:, k]
        sims[sims < thresh[:, None]] = 0.0
        return np.asarray((sp.csr_matrix(sims) @ self.X).todense(), dtype=np.float32)


class Hybrid:
    name = "Hybrid (item-kNN + content)"

    def __init__(self, cf: ItemKNN, content: ContentBased, alpha: float = 0.8):
        self.cf, self.content, self.alpha = cf, content, alpha

    def fit(self, data: RecData) -> "Hybrid":
        return self

    def score(self, users, histories) -> np.ndarray:
        return self.alpha * zscore_rows(self.cf.score(users, histories)) + \
            (1 - self.alpha) * zscore_rows(self.content.score(users, histories))
