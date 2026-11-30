from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["RECSYS_LAZY"] = "1"

import numpy as np

from recsys.data.preprocess import eval_history
from recsys.lae.closed_form import semantic_factors, semantic_matrix
from recsys.serving.service import RecommenderService
from recsys.utils import save_json


def pct(x) -> dict:
    return {"p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99))}


def api_latency(service: RecommenderService, n_requests: int) -> dict:
    from fastapi.testclient import TestClient
    from recsys.serving.api import create_app

    client = TestClient(create_app(service=service))
    rng = np.random.default_rng(0)
    users = rng.choice(sorted(service.data.test), min(n_requests, len(service.data.test)), replace=False)
    histories = [[int(service.data.item_raw[i]) for i in eval_history(service.data, u, "test")] for u in users]
    for h in histories[:10]:
        client.post("/recommend", json={"history": h})
    out = {}
    for model in service.models():
        http, inner = [], []
        for h in histories:
            t = time.perf_counter()
            r = client.post("/recommend", json={"history": h, "k": 10, "model": model})
            http.append((time.perf_counter() - t) * 1000)
            inner.append(r.json()["timings"]["total_ms"])
        out[model] = {"http_ms": pct(http), "model_ms": pct(inner)}
        print(f"{model:11s} HTTP p50={out[model]['http_ms']['p50']:.2f}ms p99={out[model]['http_ms']['p99']:.2f}ms | "
              f"model-only p50={out[model]['model_ms']['p50']:.3f}ms")
    return out


def scaling(sizes: list[int], d: int, dense_max: int) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for n in sizes:
        F = rng.normal(size=(d, n)).astype(np.float64)
        F /= np.linalg.norm(F, axis=0, keepdims=True)
        row = {"n_items": n, "dense_S_MB": n * n * 4 / 2**20, "factored_S_MB": (n + d * n) * 4 / 2**20}
        t = time.perf_counter()
        semantic_factors(F, 10.0)
        row["factored_S_seconds"] = time.perf_counter() - t
        if n <= dense_max:
            t = time.perf_counter()
            semantic_matrix(F, 10.0)
            row["dense_S_seconds"] = time.perf_counter() - t
        rows.append(row)
        print(f"n={n:>7d}  dense S: {row['dense_S_MB']:>10.1f} MB, {row.get('dense_S_seconds', float('nan')):7.2f} s | " f"factored: {row['factored_S_MB']:7.1f} MB, {row['factored_S_seconds']:6.2f} s")
    last = max((r for r in rows if "dense_S_seconds" in r), key=lambda r: r["n_items"])
    for n in (100_000, 1_000_000):
        rows.append({"n_items": n, "dense_S_MB": n * n * 4 / 2**20, "factored_S_MB": (n + d * n) * 4 / 2**20, "dense_S_seconds_extrapolated": last["dense_S_seconds"] * (n / last["n_items"]) ** 3})
    return rows


def main(artifacts: str, n_requests: int, dense_max: int) -> None:
    service = RecommenderService.load(artifacts)
    out = {"api": api_latency(service, n_requests)}
    sizes = [1000, 2000, 4000, 8000, 16000, 32000]
    out["scaling"] = scaling(sizes, d=384, dense_max=dense_max)
    save_json(out, Path(artifacts) / "latency.json")
    print(f"saved {Path(artifacts) / 'latency.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--requests", type=int, default=300)
    p.add_argument("--dense-max", type=int, default=8000, help="largest n for the dense O(n^3) test")
    a = p.parse_args()
    main(a.artifacts, a.requests, a.dense_max)
