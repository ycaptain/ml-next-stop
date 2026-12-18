"""Reproduce the two examples and secondary June comparisons without refitting."""

import csv
import json
from pathlib import Path

import numpy as np

from history import interval


def load_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def compare(root):
    rows = load_rows(root / "june.csv")
    june = json.loads((root / "june.json").read_text())
    groups = json.loads((root / "coverage.json").read_text())["jun"]
    may = json.loads((root / "influence.json").read_text())
    cap = json.loads((root / "cap.json").read_text())["selected"]

    def col(key):
        return np.array([float(row[key]) for row in rows])

    days = np.array([row["day"] for row in rows])
    y = col("y")
    exact = col("matches") > 0
    new = np.array([row["new_pair"] == "True" for row in rows])
    changed = ~exact & ~new
    assert not (exact & new).any()
    assert len(rows) == june["all"]["n"]
    pred = {k: col(k) for k in ("original", "runtime_fallback", "capped", "mlp")}
    d, r, b = pred["original"], pred["runtime_fallback"], pred["capped"]
    np.testing.assert_array_equal(r[~changed], d[~changed])
    np.testing.assert_array_equal(b, np.clip(r, d - cap, d + cap))
    error = {k: abs(p - y) for k, p in pred.items()}
    net, bounded = error["mlp"], error["capped"]
    masks = dict(all=np.ones(len(y), bool), exact=exact, changed=changed, new=new)
    result = {}
    for key, mask in masks.items():
        assert mask.sum() == groups[key]["n"]
        result[key] = {
            "n": int(mask.sum()),
            "mae": {k: float(v[mask].mean()) for k, v in error.items()},
            "mlp_minus_cap_seconds": interval(net - bounded, days, mask)[:3],
        }
    np.testing.assert_allclose(
        result["changed"]["mlp_minus_cap_seconds"], groups["mlp_minus_cap_seen"]
    )
    tail = 100.0 * (bounded > 300) - 100.0 * (net > 300)
    result["cap_minus_mlp_tail_pp"] = interval(tail, days, masks["all"])[:3]
    np.testing.assert_allclose(result["cap_minus_mlp_tail_pp"], groups["tail_pp"])
    for key in ("original", "runtime_fallback"):
        diff = bounded - error[key]
        values = interval(diff, days, masks["all"])[:3]
        np.testing.assert_allclose(values, june["all"]["capped_minus_" + key][:3])
        result[key + "_minus_cap_seconds"] = [-values[0], -values[2], -values[1]]
    feb = load_rows(root / "rules_feb.csv")[21038]
    assert feb["train_id"] == "1966" and feb["day"].startswith("2025-02-18")
    [example] = [
        row
        for row in rows
        if row["day"].startswith("2025-06-01")
        and row["train_id"] == "1540"
        and int(row["orig"]) == may["orig"]
        and int(row["dest"]) == may["dest"]
    ]
    result["illustrations_after_scoring"] = [feb, example]
    return result


if __name__ == "__main__":
    folder = Path("results")
    summary = compare(folder)
    (folder / "decisions.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "June MLP minus cap, MAE in seconds:", summary["all"]["mlp_minus_cap_seconds"]
    )
