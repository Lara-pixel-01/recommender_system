from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np


class RequestLogger:
    def __init__(self, path: str | Path | None, data, window: int = 10_000):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events = deque(maxlen=window)
        self.data = data
        self.cold = set(data.cold_items.tolist())
        p = (data.item_pop + 1) / (data.item_pop.sum() + len(data.item_pop))
        self.self_info = -np.log2(p)

    def log(self, response: dict, variant: str = "default", extra: dict | None = None) -> dict:
        items = response.get("item_idx", [])
        ev = {
            "ts": time.time(), "variant": variant, "n_history": response.get("n_history", 0),
            "fallback": response.get("fallback", False), "items": items,
            **{k: v for k, v in response.get("timings", {}).items()},
            **(extra or {}),
        }
        self.events.append(ev)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev) + "\n")
        return ev



    def summary(self) -> dict:
        ev = list(self.events)
        if not ev:
            return {"requests": 0}
        total = np.array([e.get("total_ms", 0.0) for e in ev])
        served = [i for e in ev for i in e["items"]]
        out = {
            "requests": len(ev),
            "latency_ms": {"p50": float(np.percentile(total, 50)), "p95": float(np.percentile(total, 95)),
                           "p99": float(np.percentile(total, 99))},
            "stage_mean_ms": {s: float(np.mean([e.get(s, 0.0) for e in ev])) for s in ("retrieval_ms", "ranking_ms", "rerank_ms")},
            "fallback_rate": float(np.mean([e["fallback"] for e in ev])),
            "served_catalog_coverage": len(set(served)) / max(self.data.n_items - 1, 1),
            "mean_novelty_bits": float(np.mean(self.self_info[served])) if served else 0.0,
            "new_item_share": float(np.mean([i in self.cold for i in served])) if served else 0.0,
            "empty_history_share": float(np.mean([e["n_history"] == 0 for e in ev])),
        }
        if any("clicked" in e for e in ev):
            out["ctr"] = float(np.mean([e.get("clicks", 0) / max(len(e["items"]), 1) for e in ev]))
        return out
