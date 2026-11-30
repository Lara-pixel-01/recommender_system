from __future__ import annotations

import time

import numpy as np
import torch

from recsys.classic.evaluate import cold_start, run, row
from recsys.classic.models import interaction_matrix
from recsys.data.preprocess import RecData, eval_history
from recsys.evaluation.retrieval_eval import eval_users, warm_candidates
from recsys.lae import AsRecommender
from recsys.lae.closed_form import EASE, L3AE, FactorizedL3AE
from recsys.lae.e2l3ae import E2L3AE, EncoderOnly
from recsys.lae.encoders import build_encoder, encode_all
from recsys.utils import log


def val_hit(model, data: RecData, users, hist, k: int = 10) -> float:
    topk = run(AsRecommender(model, data.n_items), data, users, hist, k, warm_candidates(data))
    return float(np.mean([data.val[u][0] in r for u, r in zip(users, topk)]))


def tune(data: RecData, X, F: np.ndarray, grid: dict, max_users: int = 1500) -> dict:
    users = eval_users(data, "val", max_users, seed=2)
    hist = {u: eval_history(data, u, "val") for u in users}
    out = {"ease": {}, "l3ae": {}, "e2l3ae_alpha": {}}
    lams = list(grid["ease_lambda"])
    for lam in lams:
        out["ease"][lam] = val_hit(EASE(lam).fit(X), data, users, hist)
    for _ in range(3):
        best = max(out["ease"], key=out["ease"].get)
        if best != max(out["ease"]):
            break
        out["ease"][best * 3] = val_hit(EASE(best * 3).fit(X), data, users, hist)
    lam_x = max(out["ease"], key=out["ease"].get)
    kds = list(grid["l3ae_lambda_kd"])
    for kd in kds:
        for lf in grid["semantic_lambda"]:
            out["l3ae"][f"{kd}|{lf}"] = val_hit(L3AE(lam_x, kd, lf).fit(X, F), data, users, hist)
    for _ in range(3):
        kd, lf = (float(v) for v in max(out["l3ae"], key=out["l3ae"].get).split("|"))
        if kd != max(kds):
            break
        kds.append(kd * 10)
        out["l3ae"][f"{kd * 10}|{lf}"] = val_hit(L3AE(lam_x, kd * 10, lf).fit(X, F), data, users, hist)
    kd, lf = (float(v) for v in max(out["l3ae"], key=out["l3ae"].get).split("|"))
    for a in grid["e2l3ae_alpha"]:
        m = E2L3AE(torch.nn.Identity(), lam_b=lam_x, lam_s=lf, alpha=a)
        m._recompute(np.asarray((X.T @ X).todense(), dtype=np.float64), F)
        m._finalise()
        out["e2l3ae_alpha"][a] = val_hit(m, data, users, hist)
    best = {"ease_lambda": lam_x, "l3ae_lambda_kd": kd, "semantic_lambda": lf,
            "e2l3ae_alpha": max(out["e2l3ae_alpha"], key=out["e2l3ae_alpha"].get)}
    log.info("LAE tuning (val HitRate@10): best %s", best)
    return {"grid_scores": {k: {str(a): b for a, b in v.items()} for k, v in out.items()}, "best": best}


def evaluate_lae(data: RecData, cfg, ks=(10, 50, 200), max_users: int | None = None, device=None) -> dict:
    device = device or torch.device("cpu")
    X = interaction_matrix(data)
    users = eval_users(data, "test", max_users)
    hist = {u: eval_history(data, u, "test") for u in users}
    cand = warm_candidates(data)

    encoder = build_encoder(data, cfg.encoder, cfg.hf_model, cfg.tfidf_dim)
    F = encode_all(encoder.to(device), data.n_items, device)
    tuning = tune(data, X, F, cfg.grid)
    b = tuning["best"]

    timings, models = {}, {}
    t = time.perf_counter(); models["EASE (linear autoencoder)"] = EASE(b["ease_lambda"]).fit(X); timings["EASE"] = time.perf_counter() - t
    t = time.perf_counter(); models["L3AE (frozen LLM embeddings)"] = L3AE(b["ease_lambda"], b["l3ae_lambda_kd"], b["semantic_lambda"]).fit(X, F)
    timings["L3AE"] = time.perf_counter() - t
    t = time.perf_counter(); fac = FactorizedL3AE(b["ease_lambda"], b["l3ae_lambda_kd"], b["semantic_lambda"]).fit(X, F)
    timings["L3AE factorized"] = time.perf_counter() - t
    max_diff = float(np.abs(fac.B - models["L3AE (frozen LLM embeddings)"].B).max())

    lr = cfg.lr_hf if getattr(encoder, "kind", "") == "hf" else cfg.lr_tfidf
    e2 = E2L3AE(encoder, lam_b=b["ease_lambda"], lam_s=b["semantic_lambda"], alpha=b["e2l3ae_alpha"],
                lam_r=1.0, gamma=cfg.gamma, epochs=cfg.epochs, T=cfg.T, lr=lr, user_batch=cfg.user_batch,
                max_items_per_batch=cfg.max_items_per_batch, n_neg=cfg.n_neg, device=device)
    t = time.perf_counter(); e2.fit(X); timings["E2L3AE"] = time.perf_counter() - t
    models["E2L3AE (end-to-end tuned encoder)"] = e2
    models["Text encoder only, frozen"] = EncoderOnly(F, "frozen")
    models["Text encoder only, E2E-tuned"] = EncoderOnly(e2.F_tuned, "tuned")

    rows, cold = {}, {}
    for name, m in models.items():
        rec = AsRecommender(m, data.n_items, name)
        topk = run(rec, data, users, hist, max(ks), cand)
        rows[name] = row(topk, users, data, "test", ks)
        cold[name] = cold_start(rec, data)
    return {
        "rows": rows, "cold_start": cold, "tuning": tuning, "fit_seconds": timings,
        "factorized_equals_dense_max_abs_diff": max_diff, "encoder": getattr(encoder, "kind", "?"),
        "encoder_dim": int(F.shape[0]), "e2l3ae_history": e2.history,
        "_artifacts": {"W_ease": models["EASE (linear autoencoder)"].B, "W_l3ae": models["L3AE (frozen LLM embeddings)"].B,
        "W_e2l3ae": e2.W, "F_frozen": F.astype(np.float32), "F_tuned": e2.F_tuned.astype(np.float32)}}
