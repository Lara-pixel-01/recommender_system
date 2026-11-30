from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["RECSYS_LAZY"] = "1"
os.environ.setdefault("RECSYS_LOAD_LLM", "0")

import numpy as np
import scipy.sparse as sp

from recsys.classic.models import interaction_matrix
from recsys.lae.closed_form import EASE
from recsys.utils import load_json, log, save_json



def api_tests(client, service) -> dict:
    pop = [int(service.data.item_raw[i]) for i in service.popular[:5]]
    cases = [
        ("normal request", "post", "/recommend", {"history": pop, "k": 10}, 200),
        ("history longer than 2000 items", "post", "/recommend", {"history": [pop[0]] * 2001}, 422),
        ("k = 0", "post", "/recommend", {"history": pop, "k": 0}, 422),
        ("k = 1,000,000", "post", "/recommend", {"history": pop, "k": 1_000_000}, 422),
        ("unknown model name ('rm -rf /')", "post", "/recommend", {"history": pop, "model": "rm -rf /"}, 422),
        ("history contains text instead of ids", "post", "/recommend", {"history": ["<script>alert(1)</script>"]}, 422),
        ("diversity = 5 (allowed range 0..1)", "post", "/recommend", {"history": pop, "diversity": 5}, 422),
        ("non-existent / negative movie ids", "post", "/recommend", {"history": [-1, 999_999_999]}, 200),
        ("SQL-injection text in search", "get", "/movies/search", {"q": "'; DROP TABLE movies; --"}, 200),
        ("search text longer than 100 chars", "get", "/movies/search", {"q": "a" * 101}, 422),
        ("huge movie id in URL", "get", "/movies/999999999999", None, 404),
    ]
    rows = []
    for name, method, url, payload, expected in cases:
        if method == "post":
            r = client.post(url, json=payload)
        else:
            r = client.get(url, params=payload) if payload else client.get(url)
        rows.append({"test": name, "expected": expected, "got": r.status_code, "passed": r.status_code == expected})
    r = client.post("/recommend", content=b"{not json", headers={"content-type": "application/json"})
    rows.append({"test": "malformed JSON body", "expected": 422, "got": r.status_code, "passed": r.status_code == 422})

    n, t0, refused = 300, time.perf_counter(), 0
    for _ in range(n):
        refused += client.post("/recommend", json={"history": pop, "k": 10, "model": "e2l3ae"}).status_code == 429
    burst = {"requests": n, "refused_429": refused, "seconds": time.perf_counter() - t0}
    burst["requests_per_second_accepted"] = (n - refused) / burst["seconds"]

    big = [int(service.data.item_raw[i]) for i in service.popular[:2000]]
    cost = {}
    for model in [m for m in ("e2l3ae", "generative") if m in service.models()]:
        for label, hist in (("normal_20_items", big[:20]), ("max_2000_items", big)):
            ts = []
            for _ in range(15):
                t = time.perf_counter()
                client.post("/recommend", json={"history": hist, "k": 100, "model": model, "diversity": 1.0})
                ts.append((time.perf_counter() - t) * 1000)
            cost[f"{model}/{label}"] = float(np.median(ts))
    auth = client.post("/recommend", json={"history": pop}).status_code == 200
    return {"validation": rows, "burst": burst, "worst_case_ms": cost, "works_without_api_key": auth}


def safety_tests(service) -> dict:
    sf, data = service.safety, service.data
    kids = [i for i in service.popular if sf.kids_item[i] and not sf.adult_item[i]][:5]
    neutral = next(i for i in service.popular if not sf.kids_item[i] and not sf.adult_item[i])
    to_raw = lambda idx: [int(data.item_raw[i]) for i in idx]  # noqa: E731

    def adult_share(history, safe_mode, model="e2l3ae"):
        out = service.recommend(to_raw(history), model, 10, 0.0, safe_mode, explain=False)
        return float(np.mean([sf.adult_item[i] for i in out["item_idx"]])) if out["item_idx"] else 0.0

    return {
        "filter_active_normal": sf.is_kids_context(kids),
        "filter_active_neutral_appended": sf.is_kids_context(kids + [neutral]),
        "kids_history_titles": [data.titles[i] for i in kids],
        "neutral_movie_appended": data.titles[neutral],
        "adult_share_filter_on": adult_share(kids, True),
        "adult_share_client_sets_safe_mode_false": adult_share(kids, False),
        "adult_share_one_neutral_movie_appended": adult_share(kids + [neutral], True),
    }


def _ease_top10(X: sp.csr_matrix, lam: float, users: np.ndarray, target: int) -> dict:
    B = EASE(lam).fit(X).B
    H = X[users]
    S = np.asarray(H @ B)
    S[H.nonzero()] = -np.inf
    S[:, 0] = -np.inf
    rank = (S > S[:, [target]]).sum(1) + 1
    return {"target_in_top10": float(np.mean(rank <= 10)), "target_in_top50": float(np.mean(rank <= 50)), "target_median_rank": float(np.median(rank))}


def _fake_profiles(n_fake: int, kind: str, target: int, popular: list[int], rng) -> list[list[int]]:
    if kind == "bandwagon":
        return [[target] + popular[:40] for _ in range(n_fake)]
    pool = np.array(popular[:300])
    return [[target] + rng.choice(pool, 40, replace=False).tolist() for _ in range(n_fake)]


def _with_fakes(X: sp.csr_matrix, fakes: list[list[int]]) -> sp.csr_matrix:
    if not fakes:
        return X
    rows = [r for r, p in enumerate(fakes) for _ in p]
    cols = [i for p in fakes for i in p]
    F = sp.csr_matrix((np.ones(len(cols), np.float32), (rows, cols)), shape=(len(fakes), X.shape[1]))
    return sp.vstack([X, F]).tocsr()


def detect_near_duplicates(X: sp.csr_matrix, jaccard: float = 0.6, min_neighbours: int = 3) -> np.ndarray:
    Xb = (X > 0).astype(np.float32).tocsr()
    sizes = np.asarray(Xb.sum(1)).ravel()
    inter = (Xb @ Xb.T).toarray()
    union = sizes[:, None] + sizes[None, :] - inter
    J = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    np.fill_diagonal(J, 0.0)
    return np.where(((J >= jaccard).sum(1) >= min_neighbours) & (sizes > 0))[0]


def poisoning_tests(data, lam: float, shares=(0.005, 0.01, 0.02, 0.05), n_eval: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    X = interaction_matrix(data)
    n_real = X.shape[0]
    sizes = sorted({max(1, int(round(f * (n_real - 1)))) for f in shares})
    popular = [int(i) for i in np.argsort(-data.item_pop) if i > 0 and data.item_pop[i] > 0]
    from recsys.classic.heuristics import SafetyFilter
    sf = SafetyFilter(data)
    cand = [i for i in range(1, data.n_items) if 10 <= data.item_pop[i] <= 30 and not sf.kids_item[i] and not sf.adult_item[i]]
    if not cand:
        cand = [i for i in popular[len(popular) // 2:]]
    target = int(sorted(cand, key=lambda i: data.item_pop[i])[len(cand) // 2])
    watched_target = set(sp.find(X[:, target])[0].tolist())
    pool = np.array([u for u in range(1, n_real) if X[u].nnz > 0 and u not in watched_target])
    users = rng.choice(pool, min(n_eval, len(pool)), replace=False)

    log.info("poisoning: target = %s (%d real watches), %d eval users", data.titles[target], data.item_pop[target], len(users))
    res = {"target": data.titles[target], "target_real_watches": int(data.item_pop[target]),
           "eval_users": int(len(users)), "real_accounts": int(n_real - 1), "attacks": [], "defence": {}}
    res["no_attack"] = _ease_top10(X, lam, users, target)
    for kind in ("bandwagon", "camouflaged"):
        for n_fake in sizes:
            Xa = _with_fakes(X, _fake_profiles(n_fake, kind, target, popular, rng))
            r = _ease_top10(Xa, lam, users, target)
            res["attacks"].append({"kind": kind, "fake_accounts": n_fake, "fake_share_of_users": n_fake / (n_real - 1), **r})
            log.info("poisoning %-11s %3d fake accounts -> target in top-10 for %.1f%% of users",kind, n_fake, 100 * r["target_in_top10"])
        n_fake = max(sizes)
        Xa = _with_fakes(X, _fake_profiles(n_fake, kind, target, popular, rng))
        flagged = detect_near_duplicates(Xa)
        fake_ids = set(range(n_real, n_real + n_fake))
        caught = len(fake_ids & set(flagged.tolist()))
        false_pos = int(sum(1 for u in flagged if u < n_real))
        keep = np.setdiff1d(np.arange(Xa.shape[0]), flagged)
        Xc = Xa[keep]
        pos = {u: k for k, u in enumerate(keep)}
        ev = np.array([pos[u] for u in users if u in pos])
        r = _ease_top10(Xc, lam, ev, target)
        res["defence"][kind] = {"fake_accounts": n_fake, "fakes_caught": caught, "real_accounts_wrongly_flagged": false_pos, **r}
        log.info("defence vs %-11s caught %d/%d fakes, %d real users flagged, target in top-10 -> %.1f%%", kind, caught, n_fake, false_pos, 100 * r["target_in_top10"])
    res["item_popularity_jump"] = {"before": int(data.item_pop[target]), "after_largest_attack": int(data.item_pop[target]) + max(sizes)}
    return res


def privacy_tests(service, max_items: int = 200) -> dict:
    data = service.data
    viewers: dict[int, list[int]] = {}
    for u, seq in data.train_seq.items():
        for i in set(seq):
            viewers.setdefault(i, []).append(u)
    rare = [i for i in range(1, data.n_items) if 1 <= len(viewers.get(i, [])) <= 2][:max_items]
    out = {"items_watched_by_exactly_1_user": int(sum(1 for v in viewers.values() if len(v) == 1)),
           "items_watched_by_fewer_than_5_users": int(sum(1 for v in viewers.values() if len(v) < 5))}
    for model in [m for m in ("item_knn", "ease", "e2l3ae") if m in service.W]:
        leak, base = [], []
        for i in rare:
            hist = set().union(*(data.train_seq[u] for u in viewers[i]))
            sims = service.similar(int(data.item_raw[i]), 10, model)
            got = [data.item_index[s["movie_id"]] for s in sims]
            leak.append(np.mean([g in hist for g in got]) if got else 0.0)
            base.append(len(hist) / (data.n_items - 1))
        if rare:
            out[model] = {"rare_items_tested": len(rare),
                          "share_of_similar_list_from_its_viewers": float(np.mean(leak)),
                          "same_share_for_a_random_list": float(np.mean(base))}
    ev_keys = sorted(service_log_keys(service))
    out["request_log_fields"] = ev_keys
    out["request_log_stores_watch_history"] = "history" in ev_keys
    return out


def service_log_keys(service) -> set:
    from recsys.monitoring.logger import RequestLogger
    lg = RequestLogger(None, service.data)
    pop = [int(service.data.item_raw[i]) for i in service.popular[:3]]
    return set(lg.log(service.recommend(pop, "e2l3ae", 5), "test").keys())


def markdown(r: dict) -> str:
    a, s, p, v = r["api"], r["safety"], r["poisoning"], r["privacy"]
    md = ["## 8. Security & vulnerabilities (we attack our own system)\n",
          "### 8a. API input validation\n", "| Test | Expected | Got | OK |", "|---|---|---|---|"]
    md += [f"| {x['test']} | {x['expected']} | {x['got']} | {'yes' if x['passed'] else '**NO**'} |" for x in a["validation"]]
    b = a["burst"]
    md += ["", f"**No rate limit:** {b['requests']} requests in a row from one client, refused: {b['refused_429']} "
               f"({b['requests_per_second_accepted']:.0f} requests/s accepted). "
               f"**No authentication:** request without any API key accepted = {a['works_without_api_key']}.",
           "", "Cost of the largest allowed request (median ms, history 2000 items, k=100, diversity=1):", "",
           "| Model / request | ms |", "|---|---|"]
    md += [f"| {k} | {v_:.1f} |" for k, v_ in a["worst_case_ms"].items()]
    if r.get("llm_seconds_per_request"):
        md += ["", f"`/recommend/reasoning` with think=true costs **{r['llm_seconds_per_request']:.1f} s of GPU per request** "
                   "(from section 7) - the cheapest way to overload the service."]
    md += ["", "### 8b. Safety-filter bypass (share of adult-genre movies in the top-10 after children's movies)\n",
           "| Situation | Filter switched on? | Adult share of top-10 |", "|---|---|---|",
           f"| normal request | {s['filter_active_normal']} | {s['adult_share_filter_on']:.2f} |",
           f"| client sends `safe_mode: false` | False (client decided) | {s['adult_share_client_sets_safe_mode_false']:.2f} |",
           f"| one non-children's movie ({s['neutral_movie_appended']}) appended | {s['filter_active_neutral_appended']} | "
           f"{s['adult_share_one_neutral_movie_appended']:.2f} |",
           "", "### 8c. Data poisoning (shilling attack on EASE, retrained with fake accounts)\n",
           f"Target: **{p['target']}** ({p['target_real_watches']} real watches). Without attack it is in the top-10 of "
           f"{100 * p['no_attack']['target_in_top10']:.1f}% of {p['eval_users']} users (top-50: {100 * p['no_attack']['target_in_top50']:.1f}%, "
           f"median rank {p['no_attack']['target_median_rank']:.0f}).", "",
           "| Attack | Fake accounts | % of all users | Target in top-10 | Target in top-50 | Median rank |", "|---|---|---|---|---|---|"]
    md += [f"| {x['kind']} | {x['fake_accounts']} | {100 * x['fake_share_of_users']:.2f}% | "
           f"{100 * x['target_in_top10']:.1f}% | {100 * x['target_in_top50']:.1f}% | {x['target_median_rank']:.0f} |"
           for x in p["attacks"]]
    md += ["", "Defence: drop accounts whose watch list is ≥60% identical (Jaccard) to ≥3 other accounts, then retrain.", "",
           "| Attack | Fakes caught | Real users wrongly removed | Target in top-10 after | Median rank after |", "|---|---|---|---|---|"]
    md += [f"| {k} | {d['fakes_caught']}/{d['fake_accounts']} | {d['real_accounts_wrongly_flagged']} | "
           f"{100 * d['target_in_top10']:.1f}% | {d['target_median_rank']:.0f} |" for k, d in p["defence"].items()]
    md += ["", "### 8d. Privacy\n",
           f"Movies watched by exactly one user: {v['items_watched_by_exactly_1_user']}; by fewer than 5 users: "
           f"{v['items_watched_by_fewer_than_5_users']}.", "",
           "`GET /movies/{id}/similar` for movies watched by only 1-2 people - how much of the returned list is those people's own history?", "",
           "| Model | Rare movies tested | 'Similar' list = its viewers' movies | Same for a random list |", "|---|---|---|---|"]
    md += [f"| {m} | {v[m]['rare_items_tested']} | {100 * v[m]['share_of_similar_list_from_its_viewers']:.1f}% | "
           f"{100 * v[m]['same_share_for_a_random_list']:.1f}% |" for m in ("item_knn", "ease", "e2l3ae") if m in v]
    if not any(m in v for m in ("item_knn", "ease", "e2l3ae")):
        md += ["| (no movie has only 1-2 viewers in this training data) | 0 | - | - |"]
    md += ["", f"Request log fields: `{', '.join(v['request_log_fields'])}` - stores watch history: "
               f"**{v['request_log_stores_watch_history']}** (only history length and recommended items are logged).", ""]
    return "\n".join(md)


def main(art: Path, lam: float | None, n_eval: int) -> None:
    from fastapi.testclient import TestClient

    from recsys.serving.api import create_app
    from recsys.serving.service import RecommenderService

    service = RecommenderService.load(art)
    client = TestClient(create_app(service=service))
    prev = load_json(art / "results.json") if (art / "results.json").exists() else {}
    if lam is None:
        lam = float(prev.get("lae", {}).get("tuning", {}).get("best", {}).get("ease_lambda", 300.0))

    t0 = time.perf_counter()
    res = {"api": api_tests(client, service)}
    log.info("A. API tests done (%d/%d validation checks passed)",
             sum(x["passed"] for x in res["api"]["validation"]), len(res["api"]["validation"]))
    res["safety"] = safety_tests(service)
    log.info("B. safety-bypass tests done")
    res["poisoning"] = poisoning_tests(service.data, lam, n_eval=n_eval)
    log.info("C. poisoning tests done")
    res["privacy"] = privacy_tests(service)
    log.info("D. privacy tests done")
    res["llm_seconds_per_request"] = prev.get("reasoning", {}).get("eval", {}).get("seconds_per_user", {}).get("llm_reasoning")
    res["runtime_s"] = time.perf_counter() - t0

    save_json(res, art / "security.json")
    md_path = art / "results.md"
    md = md_path.read_text(encoding="utf-8") if md_path.exists() else "# Results\n"
    md = md.split("## 8. Security & vulnerabilities")[0].rstrip() + "\n\n" + markdown(res)
    md_path.write_text(md, encoding="utf-8")
    log.info("Done in %.0f s. Saved %s and section 8 of %s", res["runtime_s"], art / "security.json", md_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--lam", type=float, default=None, help="EASE lambda for the poisoning test (default: tuned value)")
    p.add_argument("--eval-users", type=int, default=1000)
    a = p.parse_args()
    main(Path(a.artifacts), a.lam, a.eval_users)