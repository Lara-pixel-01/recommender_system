from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
LIGHT_BLUE = "#9ec5f4"
INK, INK2, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
MAIN = "LAE: E2L3AE (end-to-end tuned encoder)"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def hbar(ax, labels, values, highlight=None, fmt="{:.3f}"):
    hl = highlight if isinstance(highlight, (list, tuple, set)) else [highlight]
    colors = [BLUE if (highlight is None or l in hl) else LIGHT_BLUE for l in labels]
    y = range(len(labels))
    ax.barh(y, values, color=colors, height=0.6, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y), labels)
    if not ax.yaxis_inverted(): 
        ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(values):
        ax.text(v, i, " " + fmt.format(v), va="center", color=INK, fontsize=9)
    ax.set_xlim(0, max(values) * 1.2 if max(values) > 0 else 1)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(art: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    r = json.loads((art / "results.json").read_text(encoding="utf-8"))
    hist = json.loads((art / "histories.json").read_text(encoding="utf-8"))

    ret = r["retrieval"]
    names = sorted(ret, key=lambda n: -ret[n]["Recall@10"])
    deployed = [n for n in names if n.startswith("Generative")] or [MAIN]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(names) + 1.2), sharey=True)
    hbar(axes[0], names, [ret[n]["Recall@10"] for n in names], deployed)
    axes[0].set_title("Recall@10 (test set) · dark = deployed default")
    hbar(axes[1], names, [ret[n]["Coverage"] for n in names], deployed)
    axes[1].set_title("Catalogue coverage of top-10 lists")
    save(fig, out / "01_all_recommenders.png")


    cs = {k: v for k, v in r["cold_start"].items() if v}
    labels = list(cs)
    labels = sorted(labels, key=lambda k: -cs[k]["Recall@10"])
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(labels) + 1))
    hbar(ax, labels, [cs[k]["Recall@10"] for k in labels], MAIN)
    rnd = next(iter(cs.values()))["random_Recall@10"]
    ax.axvline(rnd, color=INK2, linestyle="--", linewidth=1)
    ax.text(rnd, len(labels) - 0.4, f" random = {rnd:.3f}", color=INK2, fontsize=9)
    ax.set_title("Item cold start: Recall@10 on unseen movies")
    save(fig, out / "02_cold_start.png")


    h = hist.get("E2L3AE", [])
    if h:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ep = [x["epoch"] for x in h]
        ax.plot(ep, [x["nmse"] for x in h], color=BLUE, linewidth=2, marker="o", markersize=4)
        ax.set_xlabel("epoch")
        ax.set_ylabel("NMSE (reconstruction loss)")
        ax.set_title("E2L3AE: text-encoder fine-tuning loss")
        save(fig, out / "03_e2l3ae_training.png")


    ro, co = r["retrieval"], r["cold_start"]
    fz, tn = "LAE: Text encoder only, frozen", "LAE: Text encoder only, E2E-tuned"
    if fz in ro and tn in ro:
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.4))
        hbar(axes[0], ["frozen", "E2E-tuned"], [ro[fz]["Recall@10"], ro[tn]["Recall@10"]], "E2E-tuned")
        axes[0].set_title("Text encoder alone: Recall@10")
        hbar(axes[1], ["frozen", "E2E-tuned"], [co[fz]["Recall@10"], co[tn]["Recall@10"]], "E2E-tuned")
        axes[1].set_title("Text encoder alone: cold-start Recall@10")
        save(fig, out / "04_encoder_frozen_vs_tuned.png")


    f = r["fairness"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 2.5]})
    g = f["gender"]
    hbar(axes[0], [f"{k} (n={v['n']})" for k, v in g.items()], [v["NDCG@10"] for v in g.values()])
    axes[0].set_title("NDCG@10 by gender")
    a = f["age"]
    hbar(axes[1], [f"{k} (n={v['n']})" for k, v in a.items()], [v["NDCG@10"] for v in a.values()])
    axes[1].set_title("NDCG@10 by age group")
    save(fig, out / "05_fairness.png")

    lat_path = art / "latency.json"
    if lat_path.exists():
        lat = json.loads(lat_path.read_text(encoding="utf-8"))
        models = list(lat["api"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 2.8), sharey=True)
        hbar(axes[0], models, [lat["api"][m]["http_ms"]["p50"] for m in models], "generative", "{:.2f} ms")
        axes[0].set_title("API latency p50 (HTTP, in-process)")
        hbar(axes[1], models, [lat["api"][m]["http_ms"]["p99"] for m in models], "generative", "{:.2f} ms")
        axes[1].set_title("API latency p99")
        save(fig, out / "06_api_latency.png")


        sc = [x for x in lat["scaling"] if "factored_S_seconds" in x]
        ex = [x for x in lat["scaling"] if "dense_S_seconds_extrapolated" in x]
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        n = [x["n_items"] for x in sc]
        axes[0].loglog(n, [x["dense_S_MB"] for x in sc], color=ORANGE, linewidth=2, marker="o", label="dense n×n")
        axes[0].loglog(n, [x["factored_S_MB"] for x in sc], color=BLUE, linewidth=2, marker="o", label="factored (Woodbury)")
        axes[0].set_xlabel("catalogue size n (items)")
        axes[0].set_ylabel("memory of S (MB)")
        axes[0].set_title("Memory: O(n²) vs O(dn)")
        axes[0].legend(frameon=False)
        dn = [x for x in sc if "dense_S_seconds" in x]
        axes[1].loglog([x["n_items"] for x in dn], [x["dense_S_seconds"] for x in dn], color=ORANGE, linewidth=2,
                       marker="o", label="dense n×n (measured)")
        if ex:
            axes[1].loglog([dn[-1]["n_items"]] + [x["n_items"] for x in ex],
                           [dn[-1]["dense_S_seconds"]] + [x["dense_S_seconds_extrapolated"] for x in ex],
                           color=ORANGE, linewidth=2, linestyle="--", label="dense (extrapolated, n³)")
        axes[1].loglog(n, [x["factored_S_seconds"] for x in sc], color=BLUE, linewidth=2, marker="o", label="factored")
        axes[1].set_xlabel("catalogue size n (items)")
        axes[1].set_ylabel("time to build S (s)")
        axes[1].set_title("Time: O(n³) vs ~O(d²n)")
        axes[1].legend(frameon=False)
        save(fig, out / "07_scaling_dense_vs_factored.png")
    print(f"Figures written to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    main(Path(a.artifacts), Path(a.out))
