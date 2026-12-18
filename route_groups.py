"""Exploratory decomposition of standalone network minus exact-duration lookup."""

import csv
from pathlib import Path
import numpy as np
from history import interval
from train import save

MONTHS = ("feb", "mar", "apr", "may", "jun")


def strata(matches, unseen):
    assert np.all(matches >= 0) and not np.any((matches > 0) & unseen)
    return {"exact": matches > 0, "changed": (matches == 0) & ~unseen, "new": unseen}


def decompose(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))

    def col(k):
        return np.array([float(r[k]) for r in rows])

    days = np.array([r["day"] for r in rows])
    masks = strata(col("matches"), np.array([r["new_pair"] == "True" for r in rows]))
    assert len(rows) == 30000
    err = {key: abs(col(key) - col("y")) for key in ["mlp", "original"]}
    delta = err["mlp"] - err["original"]
    out = {}
    for name, mask in dict(all=np.ones(len(days), bool), **masks).items():
        out[name] = {
            "n": int(mask.sum()),
            "gap": interval(delta, days, mask)[:3],
            "mae": {k: float(e[mask].mean()) for k, e in err.items()},
            "contribution": float(delta[mask].sum() / len(days)),
        }
    assert np.isclose(sum(out[k]["contribution"] for k in masks), out["all"]["gap"][0])
    if "capped" in rows[0]:
        e = abs(col("capped") - col("y"))
        out["tail_pp"] = interval(
            100.0 * (e > 300) - 100.0 * (err["mlp"] > 300), days, np.ones(len(e), bool)
        )[:3]
        out["mlp_minus_cap_seen"] = interval(err["mlp"] - e, days, masks["changed"])[:3]
    return out


if __name__ == "__main__":
    folder = Path("results")
    reports = {}
    for m in MONTHS:
        v = decompose(folder / ("june.csv" if m == "jun" else f"rules_{m}.csv"))
        reports[m] = v
        print(m, {k: v[k]["gap"] for k in ("all", "exact", "changed", "new")})
    save(folder / "coverage.json", reports)
