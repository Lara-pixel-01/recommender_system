from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from recsys.classic.evaluate import evaluate_classic
from recsys.data.features import build_text_embeddings
from recsys.data.preprocess import build, eval_history
from recsys.evaluation.fairness import group_metrics, popularity_bias
from recsys.evaluation.metrics import beyond_accuracy, rank_metrics
from recsys.evaluation.retrieval_eval import (evaluate_cold_start, evaluate_embedding_model, evaluate_scores, evaluate_two_tower, eval_users)
from recsys.generative.evaluate import GenerativeService, evaluate_generative
from recsys.lae.evaluate import evaluate_lae
from recsys.models.baselines import Popularity
from recsys.monitoring.simulate import ab_test, drift_scenario, service_fn
from recsys.serving.service import RecommenderService
from recsys.training.train_baselines import build_bpr, build_lightgcn, train_bpr_model
from recsys.training.train_retrieval import build_two_tower, train_two_tower
from recsys.utils import Config, get_device, load_config, log, save_json, save_pickle, set_seed, timer


def retrieval_row(metrics: dict, topk, data, item_vecs=None) -> dict:
    row = {k: metrics[k] for k in metrics if k.split("@")[0] in ("Recall", "NDCG") or k == "MRR"}
    row.update(beyond_accuracy(topk[:, :10], data.item_pop, len(data.warm_items), item_vecs))
    row["popularity_lift"] = popularity_bias(topk, data, 10)["popularity_lift"]
    return row


def add_classic(retrieval: dict, classic: dict) -> None:
    for name, row in classic["heuristics"].items():
        retrieval[name] = row
    for name, row in classic["classic"].items():
        retrieval[f"Classic: {name}"] = row


def fmt_table(rows: dict, cols: list[str]) -> str:
    head = "| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    body = ""
    for name, r in rows.items():
        cells = [f"{r[c]:.4f}" if isinstance(r.get(c), (int, float)) and r.get(c) is not None else "–" for c in cols]
        body += f"| {name} | " + " | ".join(cells) + " |\n"
    return head + body


def evaluate_service(service: RecommenderService, data, model: str, diversity: float, max_users=None) -> tuple[dict, np.ndarray, list]:
    users = eval_users(data, "test", max_users)
    cold = set(data.cold_items.tolist())
    lists, lat = [], []
    for u in users:
        items, _, t = service.recommend_idx(eval_history(data, u, "test"), model, 10, diversity, True, cold)
        lists.append(items)
        lat.append(t["total_ms"])
    lists = np.array(lists)
    m = rank_metrics(lists, [{data.test[u][0]} for u in users], ks=(10,))
    liked = np.array([data.test[u][1] >= data.like_threshold for u in users])
    hits = np.array([data.test[u][0] in r for u, r in zip(users, lists)])
    m["LikedHit@10"] = float(hits[liked].mean()) if liked.any() else 0.0
    m.update(beyond_accuracy(lists, data.item_pop, len(data.warm_items), service.item_vecs))
    m["latency_p50_ms"], m["latency_p99_ms"] = float(np.percentile(lat, 50)), float(np.percentile(lat, 99))
    return m, lists, users


def main(cfg_path: str, skip_deep: bool, max_eval_users: int | None, skip_generative: bool = False) -> None:
    cfg: Config = load_config(cfg_path)
    set_seed(cfg.seed)
    device = get_device()
    art = ROOT / cfg.data.artifacts_dir
    art.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg_path, art / "config.yaml")
    ks = tuple(cfg.eval.ks)
    max_eval_users = max_eval_users or cfg.eval.max_eval_users
    log.info("Device: %s", device)
    results, histories = {"config": cfg_path, "device": str(device)}, {}
    t_start = time.time()


    with timer("preprocess"):
        data = build(ROOT / cfg.data.raw_dir, cfg.data.cold_item_fraction, cfg.data.min_user_interactions,
                     cfg.data.like_threshold, cfg.seed)
        save_pickle(data, art / "data.pkl")
    results["dataset"] = {
        "users": len(data.train_seq), "items": data.n_items - 1, "cold_items": len(data.cold_items),
        "train_interactions": int(sum(len(s) for s in data.train_seq.values())),
        "density": float(sum(len(s) for s in data.train_seq.values()) / (len(data.train_seq) * (data.n_items - 1))),
        "raw_dir": cfg.data.raw_dir,
    }

    retrieval = {}
    m, topk, _ = evaluate_scores(Popularity(data.item_pop).item_scores(), data, "test", ks, max_eval_users)
    retrieval["Heuristic: popularity"] = retrieval_row(m, topk, data)
    with timer("Part I: classic + heuristics"):
        classic = evaluate_classic(data, ks, max_eval_users)
    add_classic(retrieval, classic)
    results["part1"] = {k: classic[k] for k in ("hybrid_tuning", "ethics_cowatched")}
    cold = {f"Classic: {k}": v for k, v in classic["cold_start"].items()}

    with timer("LAE family (EASE, L3AE, E2L3AE)"):
        lae = evaluate_lae(data, cfg.lae, ks, max_eval_users, device)
    arts = lae.pop("_artifacts")
    np.savez_compressed(art / "lae_models.npz", **arts)
    for name, row in lae["rows"].items():
        retrieval[f"LAE: {name}"] = row
    cold.update({f"LAE: {k}": v for k, v in lae["cold_start"].items()})
    histories["E2L3AE"] = lae.pop("e2l3ae_history")
    results["lae"] = {k: v for k, v in lae.items() if k not in ("rows", "cold_start")}

    gen_model = None
    if not skip_generative:
        with timer("Generative recommender (Semantic IDs)"):
            gen = evaluate_generative(data, arts["F_tuned"].T, cfg.generative, ks=(10, 50), max_users=max_eval_users, device=device)
        gen_model = gen["model"].cpu()
        torch.save({"state_dict": gen_model.state_dict(), "codes": gen_model.sids.codes, "cfg": dict(cfg.generative)},
                   art / "generative.pt")
        retrieval["Generative: Semantic-ID Transformer (OneRec-style)"] = gen["row"]
        cold["Generative: Semantic-ID Transformer (OneRec-style)"] = gen["cold_start"]
        histories["Generative"] = gen["history"]
        results["generative"] = gen["info"]

    if not skip_deep:
        bcfg = Config({**cfg.baselines, "seed": cfg.seed})
        for name, builder in [("Classic: BPR-MF (matrix factorisation)", build_bpr), ("GNN: LightGCN", build_lightgcn)]:
            with timer(name):
                model, hist = train_bpr_model(builder(data, bcfg), data, bcfg, device, name)
            histories[name] = hist
            model.eval()
            with torch.no_grad():
                U, I = model.embeddings()
            m, topk, _ = evaluate_embedding_model(U.cpu(), I.cpu(), data, "test", ks, max_eval_users)
            retrieval[name] = retrieval_row(m, topk, data, I.detach().cpu().numpy())
        text_emb, _ = build_text_embeddings(data, cfg.features.text_encoder, cfg.features.st_model, cfg.features.tfidf_dim, cfg.seed)
        set_seed(cfg.seed)
        name = "Two-Tower: sequence Transformer + text (SASRec-style)"
        with timer(name):
            tt = build_two_tower(data, text_emb, cfg.retrieval, "sequence")
            tt, hist = train_two_tower(tt, data, cfg.retrieval, device, name, seed=cfg.seed)
        histories[name] = hist
        m, topk, _ = evaluate_two_tower(tt, data, "test", device, ks, max_eval_users)
        retrieval[name] = retrieval_row(m, topk, data, tt.all_item_vectors(data.n_items, device).cpu().numpy())
        cold[name] = evaluate_cold_start(tt, data, device, ks=(10, 50))
    results["retrieval"] = retrieval
    results["cold_start"] = cold

    service = RecommenderService(data, {k[2:]: v for k, v in arts.items() if k.startswith("W_")}, arts["F_tuned"].T, generative=GenerativeService(gen_model, data) if gen_model is not None else None)
    svc = {}
    with timer("service evaluation"):
        variants = [("EASE", "ease", 0.0), ("E2L3AE", "e2l3ae", 0.0), ("E2L3AE + diversity 0.3", "e2l3ae", 0.3)]
        if gen_model is not None:
            variants.append(("Generative (Semantic IDs)", "generative", 0.0))
        for label, model, div in variants:
            svc[label], lists, users = evaluate_service(service, data, model, div, max_eval_users)
            if label == "E2L3AE":
                results["fairness"] = group_metrics(lists, users, data, "test", 10)
        results["service"] = svc
        results["ab_test"] = ab_test(service_fn(service, "ease"), service_fn(service, "e2l3ae"), data,
                                     n_users=max_eval_users, names=("EASE", "E2L3AE"))
        results["drift_scenario"] = drift_scenario(service_fn(service, "e2l3ae"), data, n_users=min(1000, len(data.test)))
    results["total_runtime_min"] = (time.time() - t_start) / 60

    save_json(results, art / "results.json")
    save_json(histories, art / "histories.json")
    write_markdown(results, art / "results.md")
    log.info("Done in %.1f min. See %s", results["total_runtime_min"], art / "results.md")


def write_markdown(r: dict, path: Path) -> None:
    md = [f"# Results\n\nConfig: `{r['config']}` · device: {r['device']} · runtime: {r['total_runtime_min']:.1f} min\n\n"]
    d = r["dataset"]
    md.append(f"**Dataset** (`{d['raw_dir']}`): {d['users']} users, {d['items']} items ({d['cold_items']} held out as cold-start), "
              f"{d['train_interactions']} training interactions, density {d['density']:.4f}.\n")
    md.append("\n## 1. All recommenders: heuristics → classic → modern (test set, top-K out of the full catalogue)\n")
    md.append("Same users, same time-based split, same metrics for every row. Popularity lift > 1 means the method "
              "pushes already-popular movies more than users actually watch them.\n\n")
    md.append(fmt_table(r["retrieval"], ["Recall@10", "NDCG@10", "Recall@50", "Recall@200", "MRR", "Coverage", "LongTailShare", "popularity_lift"]))
    lae = r["lae"]
    b = lae["tuning"]["best"]
    md.append(f"\nText encoder: `{lae['encoder']}` ({lae['encoder_dim']} dims). Tuned on validation: EASE λ={b['ease_lambda']}, "
              f"L3AE λ_KD={b['l3ae_lambda_kd']}, semantic λ={b['semantic_lambda']}, E2L3AE α={b['e2l3ae_alpha']}.\n")
    md.append(f"Factorized L3AE (ScaL3AE idea) vs dense L3AE: max |difference| = {lae['factorized_equals_dense_max_abs_diff']:.2e} "
              "(same model, without building the n×n semantic matrix).\n")
    md.append("Fit time (s): " + ", ".join(f"{k}: {v:.1f}" for k, v in lae["fit_seconds"].items()) + "\n")
    p1 = r["part1"]
    ht = p1["hybrid_tuning"]
    if "generative" in r:
        g = r["generative"]
        md.append(f"Generative model: {g['params']:,} parameters, Semantic IDs = {g['levels']} levels × {g['codebook_size']} codes "
                  f"(+1 collision code; {g['collision_rate']:.1%} of items needed it), trained in {g['fit_seconds']:.0f} s, "
                  f"{g['generate_ms_per_user']:.1f} ms per user to generate 50 items with beam search.\n")
    md.append(f"\nClassic hybrid weight α (share of item-kNN) tuned on validation: **{ht['best_alpha']}**\n")
    e = p1["ethics_cowatched"]
    md.append("\n## 1b. Ethics experiment: \"frequently watched together\" after a children's movie\n")
    md.append(f"Users whose last movie was Children's/Animation: {e['n_users_in_kids_context']}\n\n")
    if "no_filter" in e:
        md.append("| Variant | Unsafe share of top-10 (Horror/Thriller/Crime/War/Noir) | HitRate@10 |\n|---|---|---|\n")
        for k in ("no_filter", "with_safety_filter"):
            md.append(f"| {k} | {e[k]['unsafe_share@10']:.4f} | {e[k]['HitRate@10']:.4f} |\n")
        md.append(f"\nShare of these users whose next movie actually WAS an adult genre (the filter's false positives): "
                  f"{e['share_whose_next_movie_was_adult_genre']:.4f}\n")
    md.append("\n## 2. Item cold start (ranking only never-seen movies)\n")
    md.append(fmt_table({k: v for k, v in r["cold_start"].items() if v}, ["Recall@10", "NDCG@10", "Recall@50", "random_Recall@10"]))
    md.append("\n## 3. Deployed service (API code path: safety filter, exclusions, optional MMR diversity), top-10\n")
    md.append(fmt_table(r["service"], ["HitRate@10", "NDCG@10", "LikedHit@10", "Coverage", "Novelty", "ILD", "latency_p50_ms", "latency_p99_ms"]))
    f = r["fairness"]
    md.append("\n## 4. Fairness (E2L3AE service, NDCG@10 by group)\n")
    md.append("| Group | NDCG@10 | HitRate@10 | n |\n|---|---|---|---|\n")
    for grp in ("gender", "age"):
        for k, v in f[grp].items():
            md.append(f"| {grp}={k} | {v['NDCG@10']:.4f} | {v['HitRate@10']:.4f} | {v['n']} |\n")
    md.append(f"\nGender gap: {f['gender_gap_NDCG@10']:.4f} · Age gap (groups n≥20): {f['age_gap_NDCG@10']:.4f}\n")
    ab = r["ab_test"]
    a_name, b_name = ab["names"]
    md.append(f"\n## 5. Simulated A/B test (A = {a_name}, B = {b_name})\n")
    md.append(f"| Metric | A: {a_name} | B: {b_name} |\n|---|---|---|\n")
    for k in ("requests", "CTR", "session_hit_rate", "like_rate", "like_per_click"):
        a, b2 = ab["A"][k], ab["B"][k]
        md.append(f"| {k} | {a:.4f} | {b2:.4f} |\n" if isinstance(a, float) else f"| {k} | {a} | {b2} |\n")
    t = ab["session_hit_test"]
    md.append(f"\nSession hit-rate lift: {t['relative_lift']*100:+.1f}% (z={t['z']:.2f}, p={t['p_value']:.4f}, significant={t['significant_at_5pct']})\n")
    ds = r["drift_scenario"]
    md.append("\n## 6. Monitoring: drift scenario (week 2 = wave of new users with short histories)\n")
    md.append("| Signal | PSI | Status | week-1 mean | week-2 mean |\n|---|---|---|---|---|\n")
    for k, v in ds["drift"].items():
        md.append(f"| {k} | {v['psi']:.3f} | {v['status']} | {v['ref_mean']:.3f} | {v['cur_mean']:.3f} |\n")
    md.append(f"\nSession hit-rate week 1 → week 2: {ds['week1_business']['session_hit_rate']:.4f} → {ds['week2_business']['session_hit_rate']:.4f}\n")
    path.write_text("".join(md), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--skip-deep", action="store_true", help="skip BPR / LightGCN / Two-Tower baselines")
    p.add_argument("--skip-generative", action="store_true", help="skip the generative Semantic-ID model")
    p.add_argument("--max-eval-users", type=int, default=None)
    a = p.parse_args()
    main(a.config, a.skip_deep, a.max_eval_users, a.skip_generative)
