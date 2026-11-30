from __future__ import annotations

import time

import numpy as np
import torch

from recsys.data.preprocess import RecData, eval_history
from recsys.evaluation.fairness import popularity_bias
from recsys.evaluation.metrics import beyond_accuracy, rank_metrics
from recsys.evaluation.retrieval_eval import eval_users
from recsys.generative.model import GenerativeRecommender, left_pad, train_generative
from recsys.generative.semantic_ids import SemanticIDs, Trie
from recsys.utils import log


class GenerativeService:
    def __init__(self, model: GenerativeRecommender, data: RecData, beam: int = 50):
        self.model, self.data, self.beam = model.eval(), data, beam
        self.trie_all = Trie(model.sids, range(1, data.n_items))
        self.trie_warm = Trie(model.sids, data.warm_items)
        self.trie_cold = Trie(model.sids, data.cold_items)

    def generate(self, histories: list[list[int]], k: int, exclude: list[set] | None = None, trie: Trie | None = None, batch: int = 64) -> list[list[tuple[int, float]]]:
        trie = trie or self.trie_all
        out = []
        dev = next(self.model.parameters()).device
        for s in range(0, len(histories), batch):
            hs = histories[s:s + batch]
            beam = self.beam + max(len(h) for h in hs) // 4
            h = torch.tensor([left_pad(x, self.model.max_hist) for x in hs], device=dev)
            res = self.model.generate(h, trie, beam=beam)
            for r, (cands, hist) in enumerate(zip(res, hs)):
                ex = set(hist) | (exclude[s + r] if exclude else set())
                out.append([(i, sc) for i, sc in cands if i not in ex][:k])
        return out


def build(data: RecData, item_emb: np.ndarray, cfg) -> GenerativeRecommender:
    sids = SemanticIDs(item_emb, cfg.levels, cfg.codebook_size, seed=0)
    log.info("Semantic IDs: %d levels x %d codes, collision rate %.3f, vocab %d", sids.levels, sids.k, sids.collision_rate, sids.vocab_size)
    return GenerativeRecommender(sids, cfg.d_model, cfg.n_heads, cfg.enc_layers, cfg.dec_layers, cfg.max_hist, cfg.dropout)


def load_generative(path, data: RecData, device=None) -> GenerativeService:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    sids = SemanticIDs(None, cfg["levels"], cfg["codebook_size"], codes=ckpt["codes"])
    model = GenerativeRecommender(sids, cfg["d_model"], cfg["n_heads"], cfg["enc_layers"], cfg["dec_layers"], cfg["max_hist"], cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    return GenerativeService(model.to(device or "cpu"), data)


def lists_to_array(lists: list[list[tuple[int, float]]], k: int) -> np.ndarray:
    return np.array([[i for i, _ in l] + [0] * (k - len(l)) for l in lists])


def evaluate_generative(data: RecData, item_emb: np.ndarray, cfg, ks=(10, 50), max_users=None, device=None) -> dict:
    device = device or torch.device("cpu")
    model = build(data, item_emb, cfg)
    users_val = eval_users(data, "val", 500, seed=3)

    def val_fn(m):
        svc = GenerativeService(m, data, beam=20)
        lists = svc.generate([eval_history(data, u, "val") for u in users_val], 10, trie=svc.trie_warm)
        return {"val_HitRate@10": float(np.mean([data.val[u][0] in [i for i, _ in l] for u, l in zip(users_val, lists)]))}

    t = time.perf_counter()
    hist = train_generative(model, data, cfg.epochs, cfg.batch_size, cfg.lr, cfg.targets_per_user, device, log_fn=val_fn)
    for h in hist:
        log.info("[generative] epoch %d %s", h["epoch"], {k: round(v, 4) for k, v in h.items() if k != "epoch"})
    fit_s = time.perf_counter() - t


    svc = GenerativeService(model, data, beam=max(ks))
    users = eval_users(data, "test", max_users)
    t = time.perf_counter()
    lists = svc.generate([eval_history(data, u, "test") for u in users], max(ks), trie=svc.trie_warm)
    ms_per_user = (time.perf_counter() - t) * 1000 / len(users)
    topk = lists_to_array(lists, max(ks))
    m = rank_metrics(topk, [{data.test[u][0]} for u in users], ks)
    row = {key: m[key] for key in m if key.split("@")[0] in ("Recall", "NDCG") or key == "MRR"}
    row.update(beyond_accuracy(topk[:, :10], data.item_pop, len(data.warm_items)))
    row["popularity_lift"] = popularity_bias(topk, data, 10)["popularity_lift"]


    cu = sorted(data.cold_test)
    cold = {}
    if cu:
        cl = svc.generate([list(data.train_seq[u]) + [data.val[u][0], data.test[u][0]] for u in cu], 10, trie=svc.trie_cold)
        cold = rank_metrics(lists_to_array(cl, 10), [set(data.cold_test[u]) for u in cu], (10,))
        cold["random_Recall@10"] = 10 / max(len(data.cold_items), 1)
    info = {"levels": model.sids.levels, "codebook_size": model.sids.k, "collision_rate": model.sids.collision_rate,
            "vocab_size": model.sids.vocab_size, "params": int(sum(p.numel() for p in model.parameters())),
            "fit_seconds": fit_s, "generate_ms_per_user": ms_per_user}
    return {"row": row, "cold_start": cold, "info": info, "history": hist, "model": model}
