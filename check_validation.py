"""Reconstruct post hoc comparisons from the two disjoint daily ledgers."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from expanded_test import partition

root = Path("results")
parts = ["sample", "additional", "expanded"]


def read(name):
    return json.loads((root / (name + ".json")).read_text())


def ledger(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def close(a, b, tol=1e-8):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def check_months():
    data, original = read("expanded"), read("coverage")
    rows = ledger("expanded_daily")
    totals = {p: np.zeros(3) for p in parts}
    for month, key in zip(range(2, 7), ["feb", "mar", "apr", "may", "jun"]):
        m = f"2025{month:02}"
        d = data[m]
        bounds = d["bounds"]
        assert bounds["first_kept"] > bounds["last_train"]
        assert bounds["excluded"] == (5 if month == 2 else 0)
        assert bounds["screened"] - bounds["excluded"] == d["expanded"]["all"]["n"]
        assert d["sample"]["all"]["n"] == 30000
        for p in parts:
            for g in ["all", "exact", "changed", "new"]:
                selected = [
                    r
                    for r in rows
                    if r["month"] == m
                    and (p == "expanded" or p == r["part"])
                    and (g == "all" or g == r["group"])
                ]
                v = np.array(
                    [
                        [r[k] for k in ("n", "mlp_abs_sum", "lookup_abs_sum")]
                        for r in selected
                    ],
                    float,
                ).sum(0)
                n, a, b = v
                x = d[p][g]
                close(
                    [n, a / n, b / n, (a - b) / n],
                    [x["n"], x["mlp"], x["original"], x["gap"]],
                )
                if p == "sample":
                    close(x["gap"], original[key][g]["gap"][0], 0.001)
                if g == "all":
                    totals[p] += v
    close(totals["sample"] + totals["additional"], totals["expanded"], 1e-5)
    assert totals["additional"][0] == 4044327
    return {
        p: dict(n=int(n), mlp=a / n, original=b / n, gap=(a - b) / n)
        for p, (n, a, b) in totals.items()
    }


def check_june(h):
    rows = ledger("cap_daily")
    draws = np.random.default_rng(6140).integers(30, size=(10000, 30))
    for name, d in h.items():
        assert d["cap"] == 60
        for p in parts:
            day = defaultdict(lambda: np.zeros(3))
            for r in rows:
                if r["history"] == name and (p == "expanded" or r["part"] == p):
                    day[r["day"]] += np.array(
                        [r[k] for k in ("n", "fallback_abs_sum", "capped_abs_sum")],
                        float,
                    )
            assert len(day) == 30
            n, a, b = np.array([day[k] for k in sorted(day)]).T
            x = d[p]
            close(
                [n.sum(), a.sum() / n.sum(), b.sum() / n.sum()],
                [x["n"], x["runtime_fallback"], x["capped"]],
            )
            boot = (a - b)[draws].sum(1) / n[draws].sum(1)
            close(
                [(a - b).sum() / n.sum(), *np.percentile(boot, [2.5, 97.5])], x["gain"]
            )
    v, lower, u = read("june")["all"]["capped_minus_runtime_fallback"][:3]
    close([-v, -u, -lower], h["90k"]["sample"]["gain"])
    for p in parts:
        for k in ("runtime_fallback", "capped"):
            close(h["90k"][p][k], read("expanded")["202506"][p]["all"][k])


def figure(h):
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(6.6, 2.07), gridspec_kw={"width_ratios": [1, 1.4]}
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.84, bottom=0.23, wspace=0.48)
    blue, rust = "#175374", "#ac451b"
    c = read("cap")
    k = np.argmin(c["mean"])
    assert c["grid"][k] == 60
    a.plot(c["mean"], "o-", ms=4, color=blue)
    a.scatter(k, c["mean"][k], s=32, color=rust, zorder=4)
    a.set_xticks(range(7), ["0", "30", "60", "120", "240", "480", "∞"])
    a.set(xlabel="Correction limit (s)", ylabel="Mean MAE (s)", ylim=(26.91, 27.89))
    a.set_title("A   Two validation folds", loc="left", fontsize=9, weight="bold")
    a.grid(axis="y", alpha=0.22)
    labels = ["30k", "90k", "270k", "810k", "90k equal", "Full"]
    keys = ["30k", "90k", "270k", "810k", "balanced", "full"]
    b.axvline(0, color="#858585", ls="--", lw=0.9)
    for part, offset, color, marker, label in [
        ("sample", -0.15, blue, "o", "Sample"),
        ("expanded", 0.15, rust, "s", "All June"),
    ]:
        v, lower, u = np.array([h[t][part]["gain"] for t in keys]).T
        b.errorbar(
            v,
            np.arange(6) + offset,
            xerr=[v - lower, u - v],
            fmt=marker,
            color=color,
            label=label,
            ms=3.5,
            lw=1.1,
            capsize=1.8,
        )
    b.set_yticks(range(6), labels)
    b.set(ylim=(5.5, -0.55), xlim=(-0.22, 0.59), xlabel="June MAE reduction, R − B (s)")
    b.set_title("B   History", loc="left", fontsize=9, weight="bold")
    b.legend(
        loc="lower right",
        bbox_to_anchor=(1.05, 1.004),
        frameon=False,
        ncol=2,
        fontsize=8,
        columnspacing=0.7,
        handletextpad=0.2,
        borderpad=0.1,
    )
    fig.savefig(root / "sensitivity.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    _, keep = partition(np.arange(3), np.array([3, 2, 1]), 1, 1)
    np.testing.assert_array_equal(keep, [False, False, True])
    with np.testing.assert_raises(ValueError):
        partition(np.arange(3), np.array([3, 2, 1]), 1, 2)
    summary = check_months()
    hist = read("june_history")
    check_june(hist)
    s = read("shuffle")
    for mode in ["matched", "replay"]:
        mean = np.mean(s[mode], axis=0)
        close(mean, s[mode + "_mean"])
        assert s["thresholds"][np.argmin(mean)] == 1
    figure(hist)
    (root / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "Chronology, monthly strata, June day intervals and both shuffles verified.",
        summary,
    )
