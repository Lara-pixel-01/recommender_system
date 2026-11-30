from __future__ import annotations

import numpy as np
import torch

from recsys.classic.heuristics import BecauseYouWatched, CoWatched, GenrePopular, SafetyFilter
from recsys.classic.models import ContentBased, Hybrid, ItemKNN, UserKNN
from recsys.data.preprocess import RecData, eval_history
from recsys.evaluation.fairness import popularity_bias
from recsys.evaluation.metrics import beyond_accuracy, rank_metrics
from recsys.evaluation.retrieval_eval import eval_users, topk_from_scores, warm_candidates
from recsys.utils import log, timer


def run(rec, data: RecData, users: list[int], histories: dict, k: int, candidate_mask: np.ndarray,
        safety: SafetyFilter | None = None) -> np.ndarray:
    def fn(bu):
        h = [histories[u] for u in bu]
        s = rec.score(bu, h)
        if safety is not None:
            s = safety.apply(s, h)
        return torch.as_tensor(s)
    return topk_from_scores(fn, users, data, histories, k, candidate_mask, batch=256)


def row(topk: np.ndarray, users: list[int], data: RecData, split: str, ks) -> dict:
    target = data.test if split == "test" else data.val
    m = rank_metrics(topk, [{target[u][0]} for u in users], ks)
    out = {key: m[key] for key in m if key.split("@")[0] in ("Recall", "NDCG") or key == "MRR"}
    out.update(beyond_accuracy(topk[:, :10], data.item_pop, len(data.warm_items)))
    out["popularity_lift"] = popularity_bias(topk, data, 10)["popularity_lift"]
    return out


def tune_hybrid(hybrid: Hybrid, data: RecData, alphas=(0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0), max_users: int = 1000) -> dict:
    users = eval_users(data, "val", max_users, seed=1)
    hist = {u: eval_history(data, u, "val") for u in users}
    res = {}
    for a in alphas:
        hybrid.alpha = a
        topk = run(hybrid, data, users, hist, 10, warm_candidates(data))
        res[a] = float(np.mean([data.val[u][0] in row_ for u, row_ in zip(users, topk)]))
    hybrid.alpha = max(res, key=res.get)
    return {"val_HitRate@10_by_alpha": res, "best_alpha": hybrid.alpha}


def cold_start(rec, data: RecData, ks=(10, 50)) -> dict:
    users = sorted(data.cold_test)
    hist = {u: list(data.train_seq[u]) + [data.val[u][0], data.test[u][0]] for u in users}
    cand = np.zeros(data.n_items, dtype=bool)
    cand[data.cold_items] = True
    k = min(max(ks), int(cand.sum()))

    def fn(bu):
        return torch.as_tensor(rec.score(bu, [hist[u] for u in bu]))
    topk = topk_from_scores(fn, users, data, {u: [] for u in users}, k, cand, batch=256)
    res = rank_metrics(topk, [set(data.cold_test[u]) for u in users], [x for x in ks if x <= k])
    res["random_Recall@10"] = 10 / cand.sum()
    return res


def ethics_experiment(rec, data: RecData, safety: SafetyFilter, k: int = 10) -> dict:
    users = sorted(data.test)
    hist = {u: eval_history(data, u, "test") for u in users}
    kids_users = [u for u in users if safety.is_kids_context(hist[u])]
    out = {"n_users_in_kids_context": len(kids_users)}
    if not kids_users:
        return out
    for name, filt in [("no_filter", None), ("with_safety_filter", safety)]:
        topk = run(rec, data, kids_users, hist, k, warm_candidates(data), filt)
        unsafe = float(np.mean(safety.adult_item[topk[:, :k]]))
        hits = float(np.mean([data.test[u][0] in r[:k] for u, r in zip(kids_users, topk)]))
        out[name] = {"unsafe_share@10": unsafe, "HitRate@10": hits}
    out["share_whose_next_movie_was_adult_genre"] = float(np.mean([safety.adult_item[data.test[u][0]] for u in kids_users]))
    return out


def evaluate_classic(data: RecData, ks=(10, 50, 200), max_users: int | None = None) -> dict:
    users = eval_users(data, "test", max_users)
    hist = {u: eval_history(data, u, "test") for u in users}
    cand = warm_candidates(data)

    with timer("fit classic models"):
        content = ContentBased().fit(data)
        iknn = ItemKNN().fit(data)
        uknn = UserKNN().fit(data)
        hybrid = Hybrid(iknn, content)
        genre_pop = GenrePopular().fit(data)
        cowatched = CoWatched().fit(data)
        byw = BecauseYouWatched(iknn)
    tuning = tune_hybrid(hybrid, data)
    log.info("hybrid alpha tuned on validation: %s", tuning)

    results = {"heuristics": {}, "classic": {}, "hybrid_tuning": tuning}
    for group, recs in [("heuristics", [genre_pop, cowatched, byw]), ("classic", [content, iknn, uknn, hybrid])]:
        for rec in recs:
            with timer(rec.name):
                topk = run(rec, data, users, hist, max(ks), cand)
                results[group][rec.name] = row(topk, users, data, "test", ks)

    results["cold_start"] = {rec.name: cold_start(rec, data) for rec in (content, iknn, hybrid)}
    safety = SafetyFilter(data)
    results["ethics_cowatched"] = ethics_experiment(cowatched, data, safety)
    return results
