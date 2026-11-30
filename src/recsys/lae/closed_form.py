from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def gram(X: sp.spmatrix) -> np.ndarray:
    return np.asarray((X.T @ X).todense(), dtype=np.float64)


def ease_from_gram(G: np.ndarray, lam: float) -> np.ndarray:
    P = np.linalg.inv(G + lam * np.eye(G.shape[0]))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def semantic_matrix(F: np.ndarray, lam_f: float) -> np.ndarray:
    return ease_from_gram(F.T.astype(np.float64) @ F.astype(np.float64), lam_f)


def semantic_factors(F: np.ndarray, lam_f: float) -> tuple[np.ndarray, np.ndarray]:
    F = F.astype(np.float64)
    d = F.shape[0]
    G = np.linalg.inv(lam_f * np.eye(d) + F @ F.T)
    diag_pf = (1.0 - np.einsum("ij,ik,kj->j", F, G, F)) / lam_f
    gamma = 1.0 / diag_pf
    d_s = 1.0 - gamma / lam_f
    C = (G @ F) * gamma[None, :] / lam_f
    return d_s, C


class EASE:
    name = "EASE (linear autoencoder)"

    def __init__(self, lam: float = 500.0):
        self.lam = lam

    def fit(self, X: sp.spmatrix) -> "EASE":
        self.B = ease_from_gram(gram(X), self.lam).astype(np.float32)
        return self

    def score_matrix(self, H: sp.spmatrix) -> np.ndarray:
        return np.asarray(H @ self.B, dtype=np.float32)


class L3AE:
    name = "L3AE (LLM-enhanced LAE)"

    def __init__(self, lam_x: float = 300.0, lam_kd: float = 100.0, lam_f: float = 10.0):
        self.lam_x, self.lam_kd, self.lam_f = lam_x, lam_kd, lam_f

    def fit(self, X: sp.spmatrix, F: np.ndarray) -> "L3AE":
        S = semantic_matrix(F, self.lam_f)
        n = S.shape[0]
        P = np.linalg.inv(gram(X) + (self.lam_kd + self.lam_x) * np.eye(n))
        PS = P @ S
        mu = (1.0 + self.lam_kd * np.diag(PS)) / np.diag(P)
        B = self.lam_kd * PS - P * mu[None, :]
        B[np.diag_indices(n)] += 1.0
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)
        return self

    def score_matrix(self, H: sp.spmatrix) -> np.ndarray:
        return np.asarray(H @ self.B, dtype=np.float32)


class FactorizedL3AE(L3AE):
    name = "L3AE, factorized S (ScaL3AE idea)"

    def fit(self, X: sp.spmatrix, F: np.ndarray) -> "FactorizedL3AE":
        d_s, C = semantic_factors(F, self.lam_f)
        n = F.shape[1]
        P = np.linalg.inv(gram(X) + (self.lam_kd + self.lam_x) * np.eye(n))
        Psi = P @ F.T.astype(np.float64)
        diag_ps = np.diag(P) * d_s + np.einsum("ik,ki->i", Psi, C)
        mu = (1.0 + self.lam_kd * diag_ps) / np.diag(P)
        B = self.lam_kd * (P * d_s[None, :] + Psi @ C) - P * mu[None, :]
        B[np.diag_indices(n)] += 1.0
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)
        self.memory_note = {"S_dense_floats": n * n, "S_factored_floats": n + C.size}
        return self
