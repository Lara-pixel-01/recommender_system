from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from recsys.classic.heuristics import SafetyFilter
from recsys.classic.models import ItemKNN, history_matrix, interaction_matrix
from recsys.data.preprocess import RecData
from recsys.serving.reranker import mmr
from recsys.utils import load_pickle, log

MODEL_DESCRIPTIONS = {
    "e2l3ae": "E2L3AE: linear autoencoder + end-to-end fine-tuned text encoder (CIKM 2026)",
    "l3ae": "L3AE: linear autoencoder regularised by frozen LLM text embeddings",
    "ease": "EASE: closed-form linear autoencoder, interactions only",
    "generative": "Generative Transformer that writes the next movie's Semantic ID (OneRec/TIGER-style)",
    "item_knn": "Item-based collaborative filtering (cosine, top-100 neighbours)",
    "popularity": "Most-watched movies (non-personalised fallback)",
}


class RecommenderService:
    def __init__(self, data: RecData, matrices: dict, item_vecs: np.ndarray | None = None, default_model: str = "e2l3ae", generative=None, reasoner=None):
        self.data = data
        self.generative, self.reasoner = generative, reasoner
        self.W = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in matrices.items()}
        self.W.setdefault("item_knn", np.ascontiguousarray(ItemKNN().fit(data).S, dtype=np.float32))
        self.pop_scores = np.log1p(data.item_pop).astype(np.float32)
        self.default_model = default_model if default_model in self.models() else next(iter(self.W))
        base = self.default_model if self.default_model in self.W else next(iter(self.W))
        self.item_vecs = item_vecs if item_vecs is not None else self.W[base].T
        self.safety = SafetyFilter(data)
        self.cold = set(data.cold_items.tolist())
        self.popular = [int(i) for i in np.argsort(-data.item_pop) if i > 0]
        self._lower_titles = [str(t).lower() for t in data.titles]

    @classmethod
    def load(cls, artifacts_dir: str | Path) -> "RecommenderService":
        art = Path(artifacts_dir)
        data = load_pickle(art / "data.pkl")
        z = np.load(art / "lae_models.npz")
        mats = {k[2:]: z[k] for k in z.files if k.startswith("W_")}
        vecs = z["F_tuned"].T if "F_tuned" in z.files else None
        gen = reasoner = None
        if (art / "generative.pt").exists():
            from recsys.generative.evaluate import load_generative
            gen = load_generative(art / "generative.pt", data)
        if (art / "reasoning" / "meta.json").exists() and os.environ.get("RECSYS_LOAD_LLM", "1") == "1":
            try:
                from recsys.reasoning.model import ReasoningRecommender
                reasoner = ReasoningRecommender.load(art / "reasoning", data, mats["e2l3ae"])
            except Exception as e:
                log.warning("reasoning model not loaded: %s", e)
        svc = cls(data, mats, vecs, default_model="generative" if gen is not None else "e2l3ae", generative=gen, reasoner=reasoner)
        log.info("Service loaded: models=%s, default=%s, reasoning=%s, items=%d", svc.models(), svc.default_model, reasoner is not None, data.n_items - 1)
        return svc

    @classmethod
    def fit_quick(cls, data: RecData, encoder_kind: str = "tfidf", epochs: int = 1, with_generative: bool = True, with_reasoner: bool = True) -> "RecommenderService":
        from recsys.lae.closed_form import EASE, L3AE
        from recsys.lae.e2l3ae import E2L3AE
        from recsys.lae.encoders import build_encoder, encode_all

        X = interaction_matrix(data)
        enc = build_encoder(data, encoder_kind, tfidf_dim=32)
        F = encode_all(enc, data.n_items, "cpu")
        e2 = E2L3AE(enc, lam_b=50.0, lam_s=10.0, alpha=0.3, epochs=epochs, T=1, lr=1e-2, user_batch=64).fit(X)
        mats = {"e2l3ae": e2.W, "l3ae": L3AE(50.0, 50.0, 10.0).fit(X, F).B, "ease": EASE(50.0).fit(X).B}
        gen = reasoner = None
        if with_generative:
            import torch
            from recsys.generative.evaluate import GenerativeService
            from recsys.generative.model import GenerativeRecommender, train_generative
            from recsys.generative.semantic_ids import SemanticIDs
            torch.manual_seed(0)
            g = GenerativeRecommender(SemanticIDs(e2.F_tuned.T, levels=2, k=8), d_model=32, n_heads=2, enc_layers=1, dec_layers=1, max_hist=20)
            train_generative(g, data, epochs=1, batch_size=64, targets_per_user=5)
            gen = GenerativeService(g, data, beam=30)
        if with_reasoner:
            import torch
            from recsys.reasoning.model import ReasoningRecommender, add_lora, tiny_base
            rr = ReasoningRecommender(None, None, data, e2.W, n_candidates=10, max_new_tokens=8)
            ex = rr.make_examples(16)
            base, tok = tiny_base([p + " " + t for p, t in ex], torch.device("cpu"))
            reasoner = ReasoningRecommender(add_lora(base, r=2), tok, data, e2.W, n_candidates=10, max_new_tokens=8)
            reasoner.fit(ex, epochs=1, batch_size=8, grad_accum=1, lr=1e-3)
        return cls(data, mats, e2.F_tuned.T, generative=gen, reasoner=reasoner)



    def models(self) -> list[str]:
        return list(self.W) + (["generative"] if self.generative is not None else []) + ["popularity"]

    def to_idx(self, movie_ids) -> tuple[list[int], list[int]]:
        known, unknown = [], []
        for m in movie_ids:
            (known if int(m) in self.data.item_index else unknown).append(int(m))
        return [self.data.item_index[m] for m in known], unknown

    def info(self, idx: int) -> dict:
        d = self.data
        return {"movie_id": int(d.item_raw[idx]), "title": d.titles[idx], "genres": str(d.genre_str[idx]).split("|"),
            "popularity": int(d.item_pop[idx]), "is_new_item": idx in self.cold}

    def search(self, query: str, limit: int = 10) -> list[dict]:
        q = query.lower().strip()
        hits = [i for i in self.popular if q in self._lower_titles[i]] + \
               [i for i in range(1, self.data.n_items) if self.data.item_pop[i] == 0 and q in self._lower_titles[i]]
        return [self.info(i) for i in hits[:limit]]

    def scores(self, hist_idx: list[int], model: str) -> np.ndarray:
        if model == "popularity" or not hist_idx:
            return self.pop_scores.copy()
        if model == "generative":
            s = np.full(self.data.n_items, -np.inf, dtype=np.float32)
            for i, lp in self.generative.generate([hist_idx], self.generative.beam)[0]:
                s[i] = lp
            return s
        H = history_matrix([hist_idx], self.data.n_items, "binary")
        return np.asarray(H @ self.W[model], dtype=np.float32)[0]

    def explain(self, hist_idx: list[int], item: int, model: str) -> dict | None:
        W = self.W.get(model, self.W.get("e2l3ae"))
        if W is None or not hist_idx:
            return None
        contrib = W[hist_idx, item]
        j = int(np.argmax(contrib))
        return {"movie_id": int(self.data.item_raw[hist_idx[j]]), "title": self.data.titles[hist_idx[j]],
                "contribution": float(contrib[j])}


    def recommend_idx(self, hist_idx: list[int], model: str | None = None, k: int = 10, diversity: float = 0.0, safe_mode: bool = True, exclude_idx: set | None = None, n_candidates: int = 200) -> tuple[list[int], np.ndarray, dict]:
        model = model or self.default_model
        t0 = time.perf_counter()
        s = self.scores(hist_idx, model)
        t1 = time.perf_counter()
        s[0] = -np.inf
        s[list(set(hist_idx) | (exclude_idx or set()))] = -np.inf
        if safe_mode:
            s = self.safety.apply(s[None, :], [hist_idx])[0]
        n_cand = min(max(n_candidates, k), int(np.isfinite(s).sum()))
        if n_cand == 0:
            return [], s, {"scoring_ms": (t1 - t0) * 1000, "filter_rerank_ms": 0.0, "total_ms": (time.perf_counter() - t0) * 1000}
        cand = np.argpartition(-s, n_cand - 1)[:n_cand]
        cand = cand[np.argsort(-s[cand])]
        final = mmr(cand, s[cand], self.item_vecs, k, 1.0 - diversity) if diversity > 0 else cand[:k]
        t2 = time.perf_counter()
        timings = {"scoring_ms": (t1 - t0) * 1000, "filter_rerank_ms": (t2 - t1) * 1000, "total_ms": (t2 - t0) * 1000}
        return [int(i) for i in final], s, timings


    def recommend(self, history: list[int], model: str | None = None, k: int = 10, diversity: float = 0.0, safe_mode: bool = True, explain: bool = True) -> dict:
        model = model or self.default_model
        hist_idx, unknown = self.to_idx(history)
        fallback = False
        try:
            items, s, timings = self.recommend_idx(hist_idx, model, k, diversity, safe_mode)
        except Exception as e:
            log.exception("model %s failed (%s), serving popularity fallback", model, e)
            items, s, timings = self.recommend_idx(hist_idx, "popularity", k, 0.0, safe_mode)
            fallback, model = True, "popularity"
        out = []
        for rank, i in enumerate(items, 1):
            rec = {"rank": rank, **self.info(i), "score": float(s[i])}
            if explain:
                rec["because_you_watched"] = self.explain(hist_idx, i, model)
            out.append(rec)
        return {"model": model, "items": out, "item_idx": items, "unknown_movie_ids": unknown,
                "n_history": len(hist_idx), "cold_start_user": not hist_idx, "fallback": fallback, "timings": timings}

    def recommend_reasoning(self, history: list[int], k: int = 10, think: bool = True) -> dict:
        if self.reasoner is None:
            raise RuntimeError("reasoning model not available (train it with scripts/run_reasoning.py)")
        hist_idx, unknown = self.to_idx(history)
        t0 = time.perf_counter()
        out = self.reasoner.recommend(hist_idx, k, exclude=set(), think=think)
        items = [{"rank": r, **self.info(i), "probability": float(p)} for r, (i, p) in enumerate(zip(out["items"], out["probs"]), 1)]
        return {"items": items, "reasoning": out["reasoning"], "unknown_movie_ids": unknown, "n_history": len(hist_idx),
                "candidates": [self.info(i)["movie_id"] for i in out["candidates"]],
                "total_ms": (time.perf_counter() - t0) * 1000}


    def similar(self, movie_id: int, k: int = 10, model: str | None = None) -> list[dict]:
        model = model or self.default_model
        idx = self.data.item_index[int(movie_id)]
        items, s, _ = self.recommend_idx([idx], model if model in self.W else self.default_model, k, safe_mode=False)
        return [{**self.info(i), "score": float(s[i])} for i in items]
