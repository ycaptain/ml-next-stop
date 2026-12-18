"""Forward validation of a bounded timetable correction and one June test."""

import csv
import json
from pathlib import Path

import duckdb
import numpy as np
from threadpoolctl import threadpool_limits
from data import DEV, month_sample
from history import rules, interval
from train import features, fit, save, split

CAPS = (0, 30, 60, 120, 240, 480, None)


def correct(d, r, c):
    return r.copy() if c is None else d + np.clip(r - d, -c, c)


def estimates(a, b):
    target = {k: b[k] for k in ("orig", "dest", "duration")}
    target["row_id"] = np.arange(len(b["orig"]))
    with duckdb.connect() as db:
        db.register("history", {k: a[k] for k in ("orig", "dest", "duration", "y")})
        return rules(db, target)


def choose(parts, out):
    folds = []
    for i in (1, 2):
        b = parts[i]
        a, n = split(parts[:i], b)
        q = estimates(a, b)
        errors = [
            float(abs(correct(q["original"], q["runtime_fallback"], c) - b["y"]).mean())
            for c in CAPS
        ]
        folds.append(dict(n=len(a["y"]), purged=n, mae=errors))
    means = np.mean([f["mae"] for f in folds], axis=0)
    selected = CAPS[means.argmin()]
    result = dict(grid=CAPS, folds=folds, mean=means.tolist(), selected=selected)
    save(out / "cap.json", result)
    print("Cap selection", result, flush=True)
    return selected


def leave_out(b, diff):
    _, idx = np.unique(
        np.column_stack((b["orig"], b["dest"])), axis=0, return_inverse=True
    )
    freq = np.bincount(idx)
    total = np.bincount(idx, weights=diff)
    means = (diff.sum() - total) / (len(diff) - freq)
    return dict(pairs=len(freq), minimum=float(means.min()), maximum=float(means.max()))


def run(out, cache):
    parts = [month_sample(cache, m)[0] for m in DEV]
    cfg = json.loads((out / "selection.json").read_text())
    limit = choose(parts, out)
    b, counts = month_sample(cache, "202506")
    a, n = split(parts, b)
    assert n == 0 and len(a["y"]) == 90000
    q = estimates(a, b)
    d, r = q["original"], q["runtime_fallback"]
    x, z = features(a, b)
    net = fit("mlp", cfg["config"]["mlp"], x, a["y"], z, epochs=cfg["epochs"])[0]
    miss = q["n"] == 0
    pred = dict(
        original=d,
        runtime_fallback=r,
        capped=correct(d, r, limit),
        neural=np.where(miss, net, d),
        mlp=net,
    )
    errors = {k: abs(v - b["y"]) for k, v in pred.items()}
    delta = errors["capped"] - errors["runtime_fallback"]
    prev = errors["neural"] - errors["runtime_fallback"]
    direction = (b["orig"] == 220) & (b["dest"] == 455)
    full = np.ones_like(miss)
    report = dict(
        counts=counts,
        cap=limit,
        dates=len(np.unique(b["day"])),
        changed=int((pred["capped"] != r).sum()),
        omit_pair_range=leave_out(b, delta),
        previous_pair=dict(
            legs=int(direction.sum()), unmatched=int((direction & miss).sum())
        ),
        neural_minus_runtime_fallback_without_pair=interval(prev, b["day"], ~direction),
    )
    for label, mask in [
        ("all", full),
        ("unmatched", miss),
        ("seen", miss & ~q["new_pair"]),
        ("new", q["new_pair"]),
    ]:
        stats = {
            k: [
                float(e[mask].mean()),
                float(np.mean(e[mask] ** 2) ** 0.5),
                int((e[mask] > 300).sum()),
            ]
            for k, e in errors.items()
        }
        report[label] = dict(n=int(mask.sum()), scores=stats)
        if label == "all" or label == "unmatched":
            for k in ("original", "runtime_fallback", "neural"):
                report[label]["capped_minus_" + k] = interval(
                    errors["capped"] - errors[k], b["day"], mask
                )
            report[label]["neural_minus_runtime_fallback"] = interval(
                prev, b["day"], mask
            )
    with (out / "june.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow([*b, "matches", "new_pair", *pred])
        w.writerows(zip(*b.values(), q["n"], q["new_pair"], *pred.values()))
    save(out / "june.json", report)
    print(
        "June capped minus running time:",
        report["all"]["capped_minus_runtime_fallback"],
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run(Path("results"), Path("data"))
