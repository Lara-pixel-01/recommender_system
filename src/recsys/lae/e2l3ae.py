from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from recsys.lae.closed_form import gram, semantic_matrix
from recsys.lae.encoders import encode_all
from recsys.utils import log


def collaborative_B(G: np.ndarray, S_sem: np.ndarray, lam_b: float, alpha: float) -> np.ndarray:
    n = G.shape[0]
    Q = np.linalg.inv(G + lam_b * np.eye(n))
    U = Q @ (G - alpha * (G @ S_sem))
    B = U - Q * (np.diag(U) / np.diag(Q))[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def bridge_S(G: np.ndarray, B: np.ndarray, S_sem: np.ndarray, alpha: float, lam_s: float, lam_r: float) -> np.ndarray:
    n = G.shape[0]
    T = np.linalg.inv(alpha ** 2 * lam_r * G + (lam_s + 1.0) * np.eye(n))
    TH = T @ (alpha * lam_r * (G - G @ B) + S_sem)
    S = TH - T * (np.diag(TH) / np.diag(T))[None, :]
    np.fill_diagonal(S, 0.0)
    return S


def nmse(target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    keep = target.sum(1) > 0
    t = torch.nn.functional.normalize(target[keep], dim=1)
    p = torch.nn.functional.normalize(pred[keep], dim=1)
    return ((t - p) ** 2).sum(1).mean()


class E2L3AE:
    name = "E2L3AE (end-to-end tuned encoder + LAE)"

    def __init__(self, encoder: torch.nn.Module, lam_b: float = 300.0, lam_s: float = 10.0, alpha: float = 0.3,
                lam_r: float = 1.0, gamma: float = 0.01, epochs: int = 6, T: int = 2, lr: float = 1e-3,
                user_batch: int = 256, max_items_per_batch: int = 768, n_neg: int = 256, device=None, seed: int = 0):
        self.encoder = encoder
        self.lam_b, self.lam_s, self.alpha, self.lam_r, self.gamma = lam_b, lam_s, alpha, lam_r, gamma
        self.epochs, self.T, self.lr = epochs, T, lr
        self.user_batch, self.max_items, self.n_neg = user_batch, max_items_per_batch, n_neg
        self.device = device or torch.device("cpu")
        self.rng = np.random.default_rng(seed)
        self.history: list[dict] = []


    def _recompute(self, G: np.ndarray, F: np.ndarray) -> None:
        self.S_sem = semantic_matrix(F, self.lam_s)
        self.B = collaborative_B(G, self.S_sem, self.lam_b, self.alpha)
        self.S = bridge_S(G, self.B, self.S_sem, self.alpha, self.lam_s, self.lam_r)

    def _finalise(self) -> None:
        self.W = (self.B + self.alpha * self.S_sem).astype(np.float32)



    def fit(self, X: sp.csr_matrix, train_encoder: bool = True, eval_fn=None) -> "E2L3AE":
        enc, dev = self.encoder.to(self.device), self.device
        n = X.shape[1]
        G = gram(X)
        F_cache = encode_all(enc, n, dev)
        self._recompute(G, F_cache)
        self.F_frozen = F_cache.copy()
        if not train_encoder or self.epochs == 0:
            self._finalise()
            return self
        opt = torch.optim.NAdam([p for p in enc.parameters() if p.requires_grad], lr=self.lr)
        users = np.where(np.diff(X.indptr) > 0)[0]
        warm = np.where(np.asarray(X.sum(0)).ravel() > 0)[0]
        for epoch in range(1, self.epochs + 1):
            enc.train()
            self.rng.shuffle(users)
            S_t = torch.tensor(self.S, dtype=torch.float32, device=dev)
            Fc = torch.tensor(F_cache.T, dtype=torch.float32, device=dev)
            tot, tot_n, tot_a, steps = 0.0, 0.0, 0.0, 0
            for s in range(0, len(users), self.user_batch):
                bu = users[s:s + self.user_batch]
                Xu = X[bu]
                pos = np.unique(Xu.indices)
                if len(pos) > self.max_items:
                    pos = self.rng.choice(pos, self.max_items, replace=False)
                neg = self.rng.choice(warm, self.n_neg, replace=False) if len(warm) > self.n_neg else warm
                items = np.unique(np.concatenate([pos, neg]))
                Xb = torch.tensor(Xu[:, items].toarray(), dtype=torch.float32, device=dev)
                it = torch.tensor(items, device=dev)
                Fb = enc(it)
                sim = Fb @ Fb.T - torch.eye(len(items), device=dev)
                l_nmse = nmse(Xb, Xb @ sim)
                F_full = Fc.clone()
                F_full[it] = Fb
                target = S_t[:, it].T @ F_full
                l_align = ((Fb - target) ** 2).sum(1).mean()
                loss = l_nmse + self.gamma * l_align
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item(); tot_n += l_nmse.item(); tot_a += l_align.item(); steps += 1
            F_cache = encode_all(enc, n, dev)
            row = {"epoch": epoch, "loss": tot / steps, "nmse": tot_n / steps, "align": tot_a / steps}
            if epoch % self.T == 0 or epoch == self.epochs:
                self._recompute(G, F_cache)
                if eval_fn is not None:
                    self._finalise()
                    self.F_tuned = F_cache
                    row.update(eval_fn(self))
            self.history.append(row)
            log.info("[E2L3AE] epoch %d %s", epoch, {k: round(v, 4) for k, v in row.items() if k != "epoch"})
        self.F_tuned = F_cache
        self._finalise()
        return self

    def score_matrix(self, H: sp.spmatrix) -> np.ndarray:
        return np.asarray(H @ self.W, dtype=np.float32)


class EncoderOnly:
    def __init__(self, F: np.ndarray, name: str):
        Fn = F / (np.linalg.norm(F, axis=0, keepdims=True) + 1e-9)
        self.Sim = (Fn.T @ Fn).astype(np.float32)
        np.fill_diagonal(self.Sim, 0.0)
        self.Sim[0, :] = 0.0
        self.Sim[:, 0] = 0.0
        self.name = name

    def score_matrix(self, H: sp.spmatrix) -> np.ndarray:
        return np.asarray(H @ self.Sim, dtype=np.float32)
