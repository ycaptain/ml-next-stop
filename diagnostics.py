"""Post-selection checks. Do not change the frozen model."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from train import DEV, baselines, features, fit, month_sample, save, split


def check(out, cache):
    parts = [month_sample(cache, m)[0] for m in (*DEV, "202502")]
    b = parts.pop()
    a, _ = split(parts, b)
    sel = json.loads((out / "selection.json").read_text())
    with (out / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))

    def col(k):
        return np.array([float(r[k]) for r in rows])

    assert np.all(col("y") == b["y"]) and np.all(col("orig") == b["orig"])

    def keys(d):
        return list(zip(d["orig"], d["dest"], d["duration"]))

    groups = defaultdict(list)
    for k, y in zip(keys(a), a["y"]):
        groups[k].append(y)
    med = {k: np.median(v) for k, v in groups.items()}
    pairs = {k[:2] for k in groups}
    alt = np.array(
        [med.get(k, v) for k, v in zip(keys(b), baselines(a, b)["pair_median"])]
    )

    def score(pred):
        err = abs(pred - b["y"])
        return [float(np.mean(err)), float(np.mean(err**2) ** 0.5), int(sum(err > 300))]

    stats = {
        "duration_lookup": score(alt),
        "unseen_triplets": sum(k not in groups for k in keys(b)),
        "unseen_pairs": sum(k[:2] not in pairs for k in keys(b)),
        "unseen_station": int(
            sum(~np.isin(b["orig"], a["orig"]) | ~np.isin(b["dest"], a["dest"]))
        ),
        "rescued": int(
            sum((abs(col("y")) > 300) & (abs(col("mlp") - col("y")) <= 300))
        ),
        "introduced": int(
            sum((abs(col("y")) <= 300) & (abs(col("mlp") - col("y")) > 300))
        ),
    }
    for drop in ("", "time"):
        X, Z = features(a, b, drop)
        for seed in (6140, 6141, 6142):
            pred = fit(
                "mlp",
                sel["config"]["mlp"],
                X,
                a["y"],
                Z,
                epochs=sel["epochs"],
                rng=seed,
                squared=not drop,
            )[0]
            stats[("no_time_" if drop else "mse_") + str(seed)] = score(pred)
    save(out / "diagnostics.json", stats)
    print(stats)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        check(*map(Path, sys.argv[1:] or ["results", "data"]))
