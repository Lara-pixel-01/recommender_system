from __future__ import annotations

import numpy as np


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(min(expected.min(), actual.min()), max(expected.max(), actual.max()) + 1e-9, bins + 1)
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = e + eps, a + eps
    return float(np.sum((a - e) * np.log(a / e)))


def psi_status(value: float) -> str:
    return "OK" if value < 0.1 else ("WARN" if value < 0.2 else "ALERT")


def drift_report(reference_events: list[dict], current_events: list[dict], item_pop: np.ndarray) -> dict:
    def signals(events):
        return {
            "history_length": np.array([e["n_history"] for e in events]),
            "top_score": np.array([e.get("score_top1", 0.0) for e in events]),
            "recommended_item_popularity": np.log1p(np.array([item_pop[i] for e in events for i in e["items"]]))}
    ref, cur = signals(reference_events), signals(current_events)
    out = {}
    for name in ref:
        v = psi(ref[name], cur[name])
        out[name] = {"psi": v, "status": psi_status(v), "ref_mean": float(ref[name].mean()), "cur_mean": float(cur[name].mean())}
    return out
