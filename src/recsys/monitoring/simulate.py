from __future__ import annotations

import math

import numpy as np

from recsys.data.preprocess import eval_history
from recsys.monitoring.drift import drift_report
from recsys.monitoring.logger import RequestLogger


def replay(recommend_fn, data, users: list[int], logger: RequestLogger, truncate_history: int | None = None, exclude_cold: bool = True) -> list[dict]:
    cold = set(data.cold_items.tolist()) if exclude_cold else set()
    events = []
    for u in users:
        hist = eval_history(data, u, "test")
        if truncate_history is not None:
            hist = hist[-truncate_history:] if truncate_history > 0 else []
        items, timings = recommend_fn(hist, u, cold)
        target, rating = data.test[u]
        clicked = target in items
        resp = {"item_idx": items, "timings": timings, "n_history": len(hist), "fallback": False}
        ev = logger.log(resp, variant="default",
                        extra={"clicked": bool(clicked), "clicks": int(clicked),
                               "liked": bool(clicked and rating >= data.like_threshold),
                               "position": items.index(target) + 1 if clicked else None})
        events.append(ev)
    return events


def service_fn(service, model: str, k: int = 10, diversity: float = 0.0):
    def fn(hist, u, exclude):
        items, s, t = service.recommend_idx(hist, model, k, diversity, True, exclude)
        t = dict(t, score_top1=float(s[items[0]]) if items else 0.0)
        return items, t
    return fn


def business_metrics(events: list[dict], k: int = 10) -> dict:
    n = len(events)
    clicks = sum(e["clicks"] for e in events)
    likes = sum(e["liked"] for e in events)
    pos = [e["position"] for e in events if e["position"]]
    return {
        "requests": n,
        "impressions": n * k,
        "CTR": clicks / (n * k),
        "session_hit_rate": clicks / n,
        "like_rate": likes / n,
        "like_per_click": likes / max(clicks, 1),
        "mean_click_position": float(np.mean(pos)) if pos else None,
    }


def two_proportion_ztest(success_a: int, n_a: int, success_b: int, n_b: int) -> dict:
    pa, pb = success_a / n_a, success_b / n_b
    p = (success_a + success_b) / (n_a + n_b)
    se = math.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b)) or 1e-12
    z = (pb - pa) / se
    pval = math.erfc(abs(z) / math.sqrt(2))
    return {"rate_A": pa, "rate_B": pb, "relative_lift": (pb - pa) / max(pa, 1e-12), "z": z, "p_value": pval,
            "significant_at_5pct": pval < 0.05}


def ab_test(fn_a, fn_b, data, n_users: int | None = None, seed: int = 0, names=("A", "B")) -> dict:
    users = sorted(data.test.keys())
    rng = np.random.default_rng(seed)
    if n_users and len(users) > n_users:
        users = sorted(rng.choice(users, n_users, replace=False).tolist())
    rng.shuffle(users)
    half = len(users) // 2
    lg = RequestLogger(None, data)
    ma = business_metrics(replay(fn_a, data, users[:half], lg))
    mb = business_metrics(replay(fn_b, data, users[half:], lg))
    test = two_proportion_ztest(int(round(ma["session_hit_rate"] * ma["requests"])), ma["requests"], int(round(mb["session_hit_rate"] * mb["requests"])), mb["requests"])
    like_test = two_proportion_ztest(int(round(ma["like_rate"] * ma["requests"])), ma["requests"], int(round(mb["like_rate"] * mb["requests"])), mb["requests"])
    return {"names": list(names), "A": ma, "B": mb, "session_hit_test": test, "like_rate_test": like_test}


def drift_scenario(fn, data, n_users: int = 1000, seed: int = 1) -> dict:
    users = sorted(data.test.keys())
    rng = np.random.default_rng(seed)
    users = rng.choice(users, min(n_users, len(users)), replace=False).tolist()
    lg = RequestLogger(None, data)
    week1 = replay(fn, data, users, lg)
    trunc = [replay(fn, data, [u], lg, truncate_history=int(rng.integers(0, 4)))[0] for u in users[: len(users) // 2]]
    week2 = trunc + replay(fn, data, users[len(users) // 2:], lg)
    return {
        "week1_business": business_metrics(week1),
        "week2_business": business_metrics(week2),
        "drift": drift_report(week1, week2, data.item_pop)}
