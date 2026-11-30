from __future__ import annotations

import time

import numpy as np

from recsys.data.preprocess import RecData, eval_history
from recsys.evaluation.metrics import rank_metrics
from recsys.evaluation.retrieval_eval import eval_users


def evaluate_reasoning(rr, data: RecData, n_users: int = 200, k: int = 10, n_examples: int = 5, seed: int = 0) -> dict:
    users = eval_users(data, "test", n_users, seed=seed)
    cold = set(data.cold_items.tolist())
    lists = {"first_stage_E2L3AE": [], "llm_direct_answer": [], "llm_reasoning": []}
    in_cand, examples, secs = [], [], {"direct": 0.0, "reasoning": 0.0}
    for u in users:
        hist = eval_history(data, u, "test")
        state = rr.rng.bit_generator.state
        t = time.perf_counter()
        direct = rr.recommend(hist, k, exclude=cold, think=False)
        secs["direct"] += time.perf_counter() - t
        rr.rng.bit_generator.state = state
        t = time.perf_counter()
        think = rr.recommend(hist, k, exclude=cold, think=True)
        secs["reasoning"] += time.perf_counter() - t
        lists["first_stage_E2L3AE"].append(think["first_stage_top"])
        lists["llm_direct_answer"].append(direct["items"])
        lists["llm_reasoning"].append(think["items"])
        in_cand.append(data.test[u][0] in think["candidates"])
        if len(examples) < n_examples:
            examples.append({"history": [data.titles[i] for i in hist[-rr.n_hist:]],"reasoning": think["reasoning"], "recommended": [data.titles[i] for i in think["items"][:3]],
                            "actual_next_movie": data.titles[data.test[u][0]]})
    targets = [{data.test[u][0]} for u in users]
    out = {name: rank_metrics(np.array([l + [0] * (k - len(l)) for l in ls]), targets, (1, k))
           for name, ls in lists.items()}
    return {"variants": out, "next_movie_in_candidates": float(np.mean(in_cand)), "n_users": len(users),
            "seconds_per_user": {k2: v / len(users) for k2, v in secs.items()}, "examples": examples}
