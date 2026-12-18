"""Post hoc test on every later leg with a forecast time after the training cutoff."""

from pathlib import Path
import csv
import json

import duckdb
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from data import DEV, leg_tables, month_sample
from june import estimates, correct
from route_groups import MONTHS, strata
from train import features, fit_network, save, seed


def partition(od, rank, last_arrival, size=30000):
    # Preserve the original monthly sample, even when auditing additional rows.
    sampled = rank <= size
    eligible = od > last_arrival
    if not np.all(eligible[sampled]):
        raise ValueError("Training overlaps the original test sample")
    return sampled, eligible


def expanded_month(cache, month, cutoff):
    db = leg_tables(cache, month)
    b = db.execute("""select * from (
        select *,row_number() over (order by md5(concat_ws('|',day,train_id,orig,dest,pd))) as pos
        from clean) order by day,train_id,pd""").fetchnumpy()
    db.close()
    sampled, eligible = partition(b["od"], b["pos"], cutoff)
    bounds = dict(
        last_train=str(cutoff),
        first_raw=str(b["od"].min()),
        first_sample=str(b["od"][sampled].min()),
        first_kept=str(b["od"][eligible].min()),
        screened=len(eligible),
        excluded=int((~eligible).sum()),
    )
    return {k: v[eligible] for k, v in b.items()}, sampled[eligible], bounds


def record(masks, errors):
    result = {}
    for label, mask in masks.items():
        row = dict(n=int(mask.sum()))
        for method, e in errors.items():
            row[method] = float(e[mask].mean())
        row["gap"] = row["mlp"] - row["original"]
        result[label] = row
    return result


def evaluate(month, data, training, predict, root, cutoff, cap, writer):
    b, sample, bounds = expanded_month(data, month, cutoff)
    _, z = features(training, b)
    net = np.concatenate(
        [
            predict(torch.from_numpy(z[i : i + 2048].toarray()))
            for i in range(0, z.shape[0], 2048)
        ]
    )
    del z
    q = estimates(training, b)
    path = (
        "june.csv"
        if month == "202506"
        else "rules_" + MONTHS[int(month[-1]) - 2] + ".csv"
    )
    old = duckdb.read_csv(str(root / path), dtype={"train_id": "VARCHAR"}).fetchnumpy()
    assert sample.sum() == len(old["y"]) == 30000
    for k in ("pd", "od", "oa", "pa", "orig", "dest", "duration", "y"):
        np.testing.assert_array_equal(b[k][sample], old[k])
    for k in ("original", "runtime_fallback"):
        np.testing.assert_array_equal(q[k][sample], old[k])
    np.testing.assert_allclose(net[sample], old["mlp"], atol=0.001, rtol=0)
    bounds["max_prediction_delta"] = float(abs(net[sample] - old["mlp"]).max())
    forecasts = {"mlp": net, "original": q["original"]}
    if month == "202506":
        forecasts["runtime_fallback"] = q["runtime_fallback"]
        forecasts["capped"] = correct(q["original"], q["runtime_fallback"], cap)
        np.testing.assert_array_equal(forecasts["capped"][sample], old["capped"])
    errors = {k: abs(v - b["y"]) for k, v in forecasts.items()}
    groups = strata(q["n"], q["new_pair"])
    days, idx = np.unique(b["day"], return_inverse=True)
    summary = {"bounds": bounds}
    for part, keep in [
        ("sample", sample),
        ("additional", ~sample),
        ("expanded", np.ones_like(sample)),
    ]:
        masks = {"all": keep, **{k: v & keep for k, v in groups.items()}}
        summary[part] = record(masks, errors)
        if part == "expanded":
            continue
        # Store disjoint day totals so every pooled contrast can be recomputed.
        for key, mask in masks.items():
            if key == "all":
                continue
            n = np.bincount(idx[mask], minlength=len(days))
            sums = [
                np.bincount(idx[mask], weights=errors[k][mask], minlength=len(days))
                for k in ("mlp", "original")
            ]
            for day, count, x, y in zip(days, n, *sums):
                writer.writerow([month, str(day)[:10], part, key, count, x, y])
    print(month, bounds, summary["expanded"]["all"], flush=True)
    return summary


def run(root, cache):
    selection = json.loads((root / "selection.json").read_text())
    cap = json.loads((root / "cap.json").read_text())["selected"]
    pieces = [month_sample(cache, m)[0] for m in DEV]
    a = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    x, _ = features(a, {k: v[:1] for k, v in a.items()})
    predictor, _ = fit_network(
        selection["config"]["mlp"], x, a["y"], selection["epochs"], seed
    )
    values = {}
    with (root / "expanded_daily.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["month", "day", "part", "group", "n", "mlp_abs_sum", "lookup_abs_sum"]
        )
        for n in range(2, 7):
            m = f"2025{n:02d}"
            values[m] = evaluate(m, cache, a, predictor, root, a["oa"].max(), cap, w)
    save(root / "expanded.json", values)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run(Path("results"), Path("data"))
