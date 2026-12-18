"""Apply the frozen neural model and duration lookup to later months."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from data import DEV, month_sample
from threadpoolctl import threadpool_limits
from train import baselines, features, fit, save, split


def keys(d):
    return list(zip(d["orig"], d["dest"], d["duration"]))


def lookup(a, b, pair_predictions):
    groups = defaultdict(list)
    for k, y in zip(keys(a), a["y"]):
        groups[k].append(y)
    median = {k: np.median(v) for k, v in groups.items()}
    query = keys(b)
    counts = np.array([len(groups.get(k, ())) for k in query])
    pred = np.array(
        [median.get(k, fallback) for k, fallback in zip(query, pair_predictions)]
    )
    return pred, counts


def evaluate(a, b, choice, month, out, counts):
    assert a["oa"].max() < b["od"].min()
    pred = baselines(a, b)
    X, Z = features(a, b)
    pred["mlp"] = fit(
        "mlp", choice["config"]["mlp"], X, a["y"], Z, epochs=choice["epochs"]
    )[0]
    pred["lookup"], support = lookup(a, b, pred["pair_median"])
    if month == "april":
        pred["hybrid"] = np.where(support == 0, pred["mlp"], pred["lookup"])
    errors = {k: abs(v - b["y"]) for k, v in pred.items()}
    days, idx = np.unique(b["day"], return_inverse=True)
    ix = np.random.default_rng(6140).integers(len(days), size=(10000, len(days)))

    def effect(diff, mask):
        sums = np.bincount(idx, weights=diff * mask)
        n = np.bincount(idx, weights=mask)
        denom = n[ix].sum(1)
        samples = sums[ix].sum(1)[denom > 0] / denom[denom > 0]
        return [float(diff[mask].mean()), *np.percentile(samples, [2.5, 97.5]).tolist()]

    def scores(mask):
        return {
            k: [
                float(e[mask].mean()),
                float(np.mean(e[mask] ** 2) ** 0.5),
                int(sum(e[mask] > 300)),
            ]
            for k, e in errors.items()
        }

    full = np.ones(len(support), dtype=bool)
    report = dict(counts=counts, days=len(days), scores=scores(full))
    left, right = ("lookup", "hybrid") if month == "april" else ("mlp", "lookup")
    gap = errors[left] - errors[right]
    report["contrast"] = f"{left} minus {right}"
    report["mae_gap"] = effect(gap, full)
    report["tail_gap_pp"] = effect(
        100.0 * (errors[left] > 300) - 100.0 * (errors[right] > 300), full
    )
    report["positive_days"] = int(sum(np.bincount(idx, weights=gap) > 0))
    report["support"] = {}
    for key, mask in [
        ("0", support == 0),
        ("1-4", (support > 0) & (support < 5)),
        ("5-19", (support >= 5) & (support < 20)),
        ("20+", support >= 20),
    ]:
        report["support"][key] = dict(
            n=int(mask.sum()), scores=scores(mask), gap=effect(gap, mask)
        )
    with (out / (month + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*b, *pred, "support"])
        w.writerows(zip(*b.values(), *pred.values(), support))
    save(out / (month + ".json"), report)
    print(month, report["contrast"], report["mae_gap"], flush=True)


def run(out, cache):
    choice = json.loads((out / "selection.json").read_text())
    parts = [month_sample(cache, m)[0] for m in DEV]
    for month, m in [("march", "202503"), ("april", "202504")]:
        b, counts = month_sample(cache, m)
        a, purged = split(parts, b)
        assert purged == 0
        evaluate(a, b, choice, month, out, counts)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run(*map(Path, sys.argv[1:] or ["results", "data"]))
