"""Recompute the added comparisons directly from saved forecasts."""

import json
from pathlib import Path

import duckdb
import numpy as np
from retune import METHODS, GRID, SEEDS
from history import SIZES


def check(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    def rows(name):
        return duckdb.read_csv(
            str(root / (name + ".csv")), dtype={"train_id": "VARCHAR"}
        ).fetchnumpy()

    def aligned(a, b):
        for k in (
            "day",
            "train_id",
            "pd",
            "od",
            "oa",
            "pa",
            "y",
            "duration",
            "orig",
            "dest",
        ):
            np.testing.assert_array_equal(a[k], b[k])

    search = read("search")
    scores = read("refits")["scores"]
    refits = rows("refits")
    for method in METHODS:
        best = search[method]["best"]
        curves = search[method]["folds"]
        assert np.shape(curves) == (2, 6, 30) and np.isfinite(curves).all()
        score, grid, epoch = min(
            ((curves[0][j][e] + curves[1][j][e]) / 2, j, e + 1)
            for j in range(len(GRID))
            for e in range(30)
        )
        assert (best["rate"], best["decay"]) == GRID[grid]
        assert best["epochs"] == epoch and np.isclose(score, best["validation"])
        values = [abs(refits[f"{method}_{s}"] - refits["y"]).mean() for s in SEEDS]
        np.testing.assert_allclose(values, scores[method]["mae"])
        assert np.isclose(np.mean(values), scores[method]["mean"])
    print("48 tuning runs, 1,440 validation scores and 12 May refits verified.")
    hist = read("history")
    assert hist["full"]["n"] == sum(v[4] for v in list(read("counts").values())[:3])
    for month, reference in zip(
        ("feb", "mar", "apr", "may"), ("predictions", "march", "april", "refits")
    ):
        b = rows("rules_" + month)
        ref = rows(reference)
        aligned(b, ref)
        assert len(b["y"]) == 30000
        assert np.all(b["oa"] > b["od"])
        np.testing.assert_array_equal(
            (b["oa"] - b["od"]) / np.timedelta64(1, "s") - b["duration"], b["y"]
        )
        if month != "may":
            np.testing.assert_allclose(b["mlp"], ref["mlp"], atol=0.0005)
        if month in ("mar", "apr"):
            np.testing.assert_array_equal(b["matches"], ref["support"])
            np.testing.assert_allclose(b["original"], ref["lookup"])
        if month == "apr":
            np.testing.assert_allclose(b["neural"], ref["hybrid"], atol=0.0005)
        previous = None
        for size in ("30k", "90k", "270k", "810k", "full", "balanced"):
            if month not in hist[size]:
                assert month in ("feb", "mar") and size != "90k"
                continue
            if SIZES[size]:
                assert hist[size]["n"] == sum(SIZES[size])
            q = b if size == "90k" else dict(np.load(root / f"{size}_{month}.npz"))
            n, new = q["matches"], q["new_pair"]
            if previous is not None and size != "balanced":
                assert np.all(n >= previous)
            previous = n
            assert (n >= 0).all() and np.all(n[new] == 0)
            same = (n > 0) | new
            np.testing.assert_array_equal(
                q["original"][same], q["runtime_fallback"][same]
            )
            if size == "90k":
                np.testing.assert_allclose(
                    q["neural"], np.where(n > 0, q["original"], q["mlp"])
                )
            for group, keep in {
                "all": n >= 0,
                "miss": n == 0,
                "seen": (n == 0) & ~new,
                "new": new,
            }.items():
                report = hist[size][month][group]
                assert keep.sum() == report["n"]
                for label, metrics in report["scores"].items():
                    e = abs(q[label][keep] - b["y"][keep])
                    np.testing.assert_allclose(
                        [e.mean(), np.linalg.norm(e) / np.sqrt(len(e)), sum(e > 300)],
                        metrics,
                    )
                if size == "90k":
                    diff = abs(q["neural"] - b["y"]) - abs(
                        q["runtime_fallback"] - b["y"]
                    )
                    masks = [(b["day"] == day) & keep for day in np.unique(b["day"])]
                    freq = np.array([m.sum() for m in masks])
                    sums = np.array([diff[m].sum() for m in masks])
                    ix = np.random.default_rng(6140).integers(
                        len(freq), size=(10000, len(freq))
                    )
                    den = freq[ix].sum(1)
                    boot = sums[ix].sum(1)[den > 0] / den[den > 0]
                    np.testing.assert_allclose(
                        [
                            diff[keep].mean(),
                            *np.quantile(boot, [0.025, 0.975]),
                            sum(sums > 0),
                        ],
                        report["neural_minus_runtime_fallback"],
                        atol=1e-8,
                    )
        print(
            month,
            "row alignment, rule selection, stratum scores and day intervals passed.",
        )
    print("Nested sample counts and both equal-budget allocations checked.")


if __name__ == "__main__":
    check(Path("results"))
