"""Recompute scores from predictions. Exercise the replay's reveal and cancel paths."""

import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def verify(root, cache):
    def read(name):
        return json.loads((root / f"{name}.json").read_text())

    selection = read("selection")
    folds = read("folds")
    for name, cfg in selection["config"].items():
        scores = np.array([[r["mae"] for r in f[name]] for f in folds]).mean(0)
        assert folds[0][name][int(scores.argmin())]["cfg"] == cfg
        assert np.isclose(selection["scores"][name], min(scores))
        if name == "mlp":
            curves = [f[name][int(scores.argmin())]["curve"] for f in folds]
            epochs = [int(np.argmin(c)) + 1 for c in curves]
            assert selection["best_epochs"] == epochs
            assert selection["epochs"] == int(np.ceil(np.mean(epochs)))
    assert selection["model"] == min(selection["scores"], key=selection["scores"].get)
    print(
        "Selection checked against validation curves:",
        selection["model"],
        selection["epochs"],
    )
    controls = read("controls")
    for fold in controls.values():
        for method in ("linear_L1", "linear_L2", "mlp_L1", "mlp_L2"):
            assert np.asarray(fold["scores"][method]).shape == (3, 3)
    print("Two folds and 24 matched model fits recorded.")
    for file, month in [("predictions", 2), ("march", 3), ("april", 4)]:
        with (root / f"{file}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert (
            len(rows)
            == len(set((r["day"], r["train_id"], r["pd"]) for r in rows))
            == 30000
        )
        for r in rows:
            pd, pa, od, oa, day = (
                datetime.fromisoformat(r[k]) for k in ("pd", "pa", "od", "oa", "day")
            )
            assert day.month == month and od < oa and r["orig"] != r["dest"]
            assert (pa - pd).total_seconds() == float(r["duration"])
            assert (od - pd).total_seconds() == float(r["delay"])
            assert (oa - pa).total_seconds() == float(r["delay"]) + float(r["y"])
        if month == 2:
            scores = {
                k: [m["mae"], m["rmse"], m["over300"]]
                for k, m in read("summary")["metrics"].items()
            }
        else:
            report = read(file)
            scores = report["scores"]
            assert sum(v["n"] for v in report["support"].values()) == len(rows)
            for row in rows:
                matches = int(row["support"])
                assert matches >= 0
                if not matches:
                    assert float(row["lookup"]) == float(row["pair_median"])
                if month == 4:
                    expected = row["lookup" if matches else "mlp"]
                    assert float(row["hybrid"]) == float(expected)
            left, right = report["contrast"].split(" minus ")
            gap = np.mean(
                [
                    abs(float(r[left]) - float(r["y"]))
                    - abs(float(r[right]) - float(r["y"]))
                    for r in rows
                ]
            )
            assert np.isclose(gap, report["mae_gap"][0])
        for k, target in scores.items():
            err = np.array([abs(float(r[k]) - float(r["y"])) for r in rows])
            assert np.allclose(
                [err.mean(), np.mean(err**2) ** 0.5, sum(err > 300)], target, atol=1e-5
            )
        print(file, len(rows), len(scores), "models and checks passed")
    for answer in ("y", "n"):
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("replay.py")),
                "21039",
                "--out",
                str(root),
                "--cache",
                str(cache),
            ],
            input=answer + "\n",
            capture_output=True,
            text=True,
            check=True,
        )
        before, after = result.stdout.split("Reveal recorded arrival?")
        assert (
            "1966" in before
            and "18:29:37" not in before
            and ("18:29:37" in after) == (answer == "y")
        )
    print("Reveal and decline passed.")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:] or ["results", "data"]))
