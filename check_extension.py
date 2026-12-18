"""Check forest selection, the overlap of training curves and all monthly contrasts."""

from pathlib import Path
import json

import duckdb
import numpy as np

from forest_grid import GRID
from route_groups import MONTHS
from train import save


def read(name):
    return json.loads((root / (name + ".json")).read_text())


def table(name):
    return duckdb.read_csv(
        str(root / (name + ".csv")), dtype={"train_id": "VARCHAR"}
    ).fetchnumpy()


def forest():
    grid = read("forest_grid")
    folds = read("folds")
    score = np.asarray(grid["folds"])
    assert score.shape == (2, 6) and np.isfinite(score).all()
    assert [tuple(c) for c in grid["grid"]] == GRID
    np.testing.assert_allclose(score[:, 0], [f["forest"][2]["mae"] for f in folds])
    np.testing.assert_allclose(grid["mean"], score.mean(0))
    k = grid["selected"]
    assert score.mean(0).argmin() == k
    feb = table("predictions")
    pred = np.load(root / "forest_feb.npy")
    assert pred.shape == (30000,) and np.isfinite(pred).all()
    error = abs(feb["y"] - pred)
    return dict(
        setting=GRID[k],
        validation=score[:, k].mean(),
        feb_mae=error.mean(),
        feb_rmse=np.sqrt((error**2).mean()),
        feb_n300=int((error > 300).sum()),
    )


def epochs():
    paths = read("long_run")
    folds = read("folds")
    search = read("search")["mlp_L1"]
    assert paths["seeds"] == [6140, 6141, 6142]
    result = {}
    for name in ["replay", "matched"]:
        a = np.array(paths[name]["curves"])
        assert a.shape == (3, 2, 100) and np.isfinite(a).all()
        for i, f in enumerate(folds):
            previous = (
                f["mlp"][1]["curve"] if name == "replay" else search["folds"][i][3]
            )
            np.testing.assert_allclose(a[0, i, : len(previous)], previous, atol=1e-6)
        means = a.mean(axis=(0, 1))
        np.testing.assert_allclose(means, paths[name]["mean"])
        k = int(means.argmin())
        assert paths[name]["epoch"] == k + 1
        assert (
            paths[name]["seed_epochs"] == (a.mean(axis=1).argmin(axis=1) + 1).tolist()
        )
        result[name] = dict(
            epoch=k + 1,
            minimum=means[k],
            at30=means[29],
            at60=means[59],
            at100=means[99],
            gain=min(means[:30]) - means[k],
        )
    return result


def groups():
    reports = read("coverage")
    by_month = read("history")["90k"]
    by_month["jun"] = read("june")
    total = {}
    for m in MONTHS:
        a = table("june" if m == "jun" else "rules_" + m)
        days, indices = np.unique(a["day"], return_inverse=True)
        n = len(days)
        assert len(indices) == 30000
        draws = np.random.default_rng(6140).integers(n, size=(10000, n))
        # Recount each date in each bootstrap draw, then weight daily sums.
        w = np.stack([(draws == i).sum(axis=1) for i in range(n)], axis=1)

        def contrast(delta, mask):
            count = w @ np.bincount(indices[mask], minlength=n)
            sums = w @ np.bincount(indices[mask], weights=delta[mask], minlength=n)
            return [
                delta[mask].mean(),
                *np.percentile(sums[count > 0] / count[count > 0], [2.5, 97.5]),
            ]

        masks = {
            "exact": a["matches"] > 0,
            "changed": (~a["new_pair"]) & (a["matches"] == 0),
            "new": a["new_pair"],
        }
        np.testing.assert_array_equal(
            sum(v.astype(int) for v in masks.values()), np.ones(len(indices))
        )
        diff = abs(a["mlp"] - a["y"]) - abs(a["original"] - a["y"])
        all_rows = np.ones(len(indices), bool)
        for label, mask in dict(all=all_rows, **masks).items():
            item = reports[m][label]
            assert item["n"] == mask.sum()
            np.testing.assert_allclose(item["gap"], contrast(diff, mask))
            for k in ("mlp", "original"):
                value = abs(a[k] - a["y"])[mask].mean()
                np.testing.assert_allclose(item["mae"][k], value)
                if label != "exact":
                    field = "seen" if label == "changed" else label
                    np.testing.assert_allclose(
                        value, by_month[m][field]["scores"][k][0]
                    )
            agg = total.setdefault(label, dict(n=0, contribution=0.0))
            agg["n"] += int(mask.sum())
            agg["contribution"] += diff[mask].sum() / 150000
        if m == "jun":
            e, f = abs(a["capped"] - a["y"]), abs(a["mlp"] - a["y"])
            np.testing.assert_allclose(
                reports[m]["tail_pp"],
                contrast(100.0 * (e > 300) - 100.0 * (f > 300), all_rows),
            )
            np.testing.assert_allclose(
                reports[m]["mlp_minus_cap_seen"], contrast(f - e, masks["changed"])
            )
    assert sum(total[k]["n"] for k in masks) == total["all"]["n"] == 150000
    np.testing.assert_allclose(
        sum(total[k]["contribution"] for k in masks), total["all"]["contribution"]
    )
    return total


if __name__ == "__main__":
    root = Path("results")
    result = dict(forest=forest(), epochs=epochs(), groups=groups())
    print(
        "Expanded validation, 12 curves, and 150,000 coverage classifications checked."
    )
    print(json.dumps(result, indent=2))
    save(root / "extension.json", result)
