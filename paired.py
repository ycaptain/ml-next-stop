"""Paired date-block intervals from existing test predictions. No training or threshold fitting."""

import csv
import json
from pathlib import Path

import numpy as np

root = Path("results")
output = {}
for month, file, other in [
    ("February", "predictions.csv", "carry"),
    ("March", "march.csv", "lookup"),
]:
    with (root / file).open() as fh:
        rows = list(csv.DictReader(fh))

    def val(k):
        return np.array([float(r[k]) for r in rows])

    day, idx = np.unique([r["day"][:10] for r in rows], return_inverse=True)
    sample = np.random.default_rng(6140).integers(len(day), size=(10000, len(day)))
    count = np.bincount(idx)

    def compare(diff):
        total = np.bincount(idx, weights=diff)
        means = total[sample].sum(1) / count[sample].sum(1)
        return np.round([diff.mean(), *np.quantile(means, [0.025, 0.975])], 4).tolist()

    e1 = abs(val("mlp") - val("y"))
    e2 = abs(val(other) - val("y"))
    assert len(e1) == 30000
    result = {
        "comparison": "MLP minus " + other,
        "MAE_seconds": compare(e1 - e2),
        "over_300_percentage_points": compare(100.0 * (e1 > 300) - 100.0 * (e2 > 300)),
        "over_300_counts": [int(sum(e1 > 300)), int(sum(e2 > 300))],
    }
    if month == "March":
        s = val("support")
        result["support"] = {}
        for name, m in [
            ("0", s == 0),
            ("1-4", (s > 0) & (s < 5)),
            ("5-19", (s >= 5) & (s < 20)),
            ("20+", s >= 20),
        ]:
            n = np.bincount(idx, weights=m)
            dif = np.bincount(idx, weights=m * (e1 - e2))
            boots = dif[sample].sum(1) / n[sample].sum(1)
            result["support"][name] = {
                "n": int(m.sum()),
                "MLP_minus_lookup_s": np.round(
                    [(e1 - e2)[m].mean(), *np.quantile(boots, [0.025, 0.975])], 3
                ).tolist(),
            }
    output[month] = result
(root / "paired.json").write_text(json.dumps(output, indent=2))
print(output)
