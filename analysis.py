"""Paired February errors and two figures for the report."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(out):
    return list(csv.DictReader((out / "predictions.csv").open()))


def main(out):
    records = rows(out)
    selection = json.loads((out / "selection.json").read_text())
    folds = json.loads((out / "folds.json").read_text())
    best = selection["model"]

    def col(k):
        return np.array([float(r[k]) for r in records])

    date, idx = np.unique([r["day"][:10] for r in records], return_inverse=True)
    n = len(date)
    freq = np.bincount(idx)
    samples = np.random.default_rng(6140).integers(0, n, (10000, n))
    y = col("y")

    def paired(difference):
        sums = np.bincount(idx, weights=difference)
        means = sums[samples].sum(1) / freq[samples].sum(1)
        return [
            float(difference.mean()),
            *np.percentile(means, [2.5, 97.5]).tolist(),
            int((sums > 0).sum()),
        ]

    errors = {
        k: abs(col(k) - y)
        for k in list(records[0])[list(records[0]).index("schedule") :]
    }
    metrics = {}
    for k, e in errors.items():
        metrics[k] = dict(
            mae=e.mean(),
            rmse=np.mean(e**2) ** 0.5,
            median=np.median(e),
            p95=np.percentile(e, 95),
            over300=int(sum(e > 300)),
            gap=paired(e - errors[best]),
        )
    groups = {}

    def compare(name, mask):
        groups[name] = [
            int(mask.sum()),
            *[
                errors[k][mask].mean()
                for k in ("carry", "pair_mean", "pair_median", best)
            ],
        ]

    d = col("delay")
    t = col("duration")
    for name, mask in [
        ("early", d < 0),
        ("0-119", (d >= 0) & (d < 120)),
        ("120-299", (d >= 120) & (d < 300)),
        ("300+", d >= 300),
        ("<180", t < 180),
        ("180-359", (t >= 180) & (t < 360)),
        ("360+", t >= 360),
    ]:
        compare(name, mask)
    pairs = [r["orig"] + "-" + r["dest"] for r in records]
    for pair, _ in Counter(pairs).most_common(5):
        compare(pair, np.array(pairs) == pair)
    delta = errors["carry"] - errors[best]
    detail = {
        "improved": int(sum(delta > 0)),
        "degraded": int(sum(delta < 0)),
        "dates": n,
        "runs": len(set((r["day"], r["train_id"]) for r in records)),
        "pairs": len(set(pairs)),
        "gain": delta[delta > 0].mean(),
        "cost": -delta[delta < 0].mean(),
        "max": float(max(errors[best])),
        "over300_sse_share": float(
            sum(errors[best][errors[best] > 300] ** 2) / sum(errors[best] ** 2)
        ),
        "over300_mae_share": float(
            sum(errors[best][errors[best] > 300]) / sum(errors[best])
        ),
    }
    summary = dict(metrics=metrics, groups=groups, detail=detail)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for k, v in summary.items():
        print(k, v)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
        }
    )
    colors = ["#074d63", "#b64c22"]
    fig, axs = plt.subplots(
        1, 2, figsize=(6.48, 2.45), sharey=True, layout="constrained"
    )
    for i, ax in enumerate(axs):
        for j, r in enumerate(folds[i]["mlp"]):
            c = r["curve"]
            lr, decay = r["cfg"]
            ax.plot(
                np.arange(len(c)) + 1,
                c,
                linestyle="--" if decay else "-",
                color=colors[j // 2],
                lw=1.6,
                label=f"{lr:g} / {decay:g}",
            )
            ax.scatter(np.argmin(c) + 1, min(c), s=15, color=colors[j // 2])
        ax.set(
            xlabel="Epoch",
            title=["December validation", "January validation"][i],
            xlim=(0, 31),
        )
        ax.grid(axis="y", alpha=0.2)
    axs[0].set_ylabel("MAE (s)")
    axs[1].legend(
        fontsize=7, frameon=False, title="Step size / decay", title_fontsize=8
    )
    fig.savefig(out / "learning.pdf")
    fig, ax = plt.subplots(figsize=(6.48, 2.5), layout="constrained")
    for j, k in enumerate(("carry", "pair_median")):
        diff = errors[k] - errors[best]
        avg = np.bincount(idx, weights=diff) / freq
        ax.plot(
            np.arange(1, n + 1),
            avg,
            color=colors[j],
            lw=1.3,
            marker=["o", "s"][j],
            ms=3,
            label=["Carry forward", "Pair median"][j],
        )
        print(k, avg.round(2))
    ax.axhline(0, lw=0.8, color="black")
    ax.set(
        xlabel="February 2025 service day",
        ylabel="Reduction in MAE (s)",
        xticks=[1, 4, 7, 10, 13, 16, 19, 22, 25, 28],
        xlim=(0.5, 28.5),
    )
    ax.legend(
        ncols=2,
        fontsize=9,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 1.2),
    )
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "daily.pdf")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
