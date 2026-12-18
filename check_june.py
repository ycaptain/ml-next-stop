"""Audit the cap, all stored June forecasts, paired limits and deletion results."""

import json
from pathlib import Path

import duckdb
import numpy as np


def check(root):
    cap = json.loads((root / "cap.json").read_text())
    results = json.loads((root / "june.json").read_text())
    raw = np.array([f["mae"] for f in cap["folds"]])
    assert raw.shape == (2, 7) and np.isfinite(raw).all()
    np.testing.assert_allclose(raw.mean(0), cap["mean"])
    c = cap["grid"][int(raw.mean(0).argmin())]
    assert c == results["cap"] and cap["grid"] == [0, 30, 60, 120, 240, 480, None]
    b = duckdb.read_csv(
        str(root / "june.csv"), dtype={"train_id": "VARCHAR"}
    ).fetchnumpy()
    y = b["y"]
    assert len(y) == len(set(zip(b["day"], b["train_id"], b["pd"]))) == 30000
    assert (b["day"].astype("datetime64[M]") == np.datetime64("2025-06")).all()
    np.testing.assert_array_equal(
        (b["oa"] - b["od"]) / np.timedelta64(1, "s") - b["duration"], y
    )
    miss = b["matches"] == 0
    new = b["new_pair"]
    assert (miss | ~new).all()
    d, r = b["original"], b["runtime_fallback"]
    np.testing.assert_array_equal(d[~miss | new], r[~miss | new])
    np.testing.assert_array_equal(b["neural"], np.where(miss, b["mlp"], d))
    np.testing.assert_array_equal(
        b["capped"], r if c is None else np.minimum(d + c, np.maximum(r, d - c))
    )
    assert results["changed"] == int((b["capped"] != r).sum())
    error = {
        k: abs(b[k] - y)
        for k in ("original", "runtime_fallback", "neural", "mlp", "capped")
    }
    for label, sub in [
        ("all", np.ones(len(y), bool)),
        ("unmatched", miss),
        ("seen", miss & ~new),
        ("new", new),
    ]:
        stat = results[label]
        assert stat["n"] == int(sub.sum())
        for key, e in error.items():
            z = e[sub]
            np.testing.assert_allclose(
                stat["scores"][key],
                [z.mean(), np.linalg.norm(z) / np.sqrt(len(z)), sum(z > 300)],
            )
    diff = error["capped"] - error["runtime_fallback"]
    days = np.unique(b["day"])
    assert len(days) == results["dates"]
    blocks = [diff[b["day"] == day] for day in days]
    sums = np.array([block.sum() for block in blocks])
    freq = np.array([len(block) for block in blocks])
    ix = np.random.default_rng(6140).integers(len(days), size=(10000, len(days)))
    boot = sums[ix].sum(1) / freq[ix].sum(1)
    np.testing.assert_allclose(
        results["all"]["capped_minus_runtime_fallback"],
        [diff.mean(), *np.quantile(boot, [0.025, 0.975]), sum(sums > 0)],
    )
    pairs = set(zip(b["orig"], b["dest"]))
    deleted = []
    for u, v in pairs:
        keep = (b["orig"] != u) | (b["dest"] != v)
        deleted.append(diff[keep].mean())
    lo = results["omit_pair_range"]
    np.testing.assert_allclose(
        [len(pairs), min(deleted), max(deleted)],
        [lo["pairs"], lo["minimum"], lo["maximum"]],
    )
    old = json.loads((root / "influence.json").read_text())
    assert (old["orig"], old["dest"]) == (220, 455)
    mask = (b["orig"] == old["orig"]) & (b["dest"] == old["dest"])
    assert sum(mask) == results["previous_pair"]["legs"]
    assert sum(mask & miss) == results["previous_pair"]["unmatched"]
    gap = error["neural"] - error["runtime_fallback"]
    np.testing.assert_allclose(
        [gap.mean(), gap[~mask].mean()],
        [
            results["all"]["neural_minus_runtime_fallback"][0],
            results["neural_minus_runtime_fallback_without_pair"][0],
        ],
    )
    print(
        "June: verified cap selection, 30,000 rows, subgroup scores, 10,000 paired day draws and",
        len(pairs),
        "pair deletions.",
    )


if __name__ == "__main__":
    check(Path("results"))
