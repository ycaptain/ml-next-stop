"""Post hoc sensitivity to shuffle and to history size. No change to test choices."""

import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data import DEV, month_sample
from expanded_test import expanded_month
from history import ranked_history, rules, SIZES, interval
from june import estimates, correct
from retune import SEEDS
from train import features, fit, save, split

THRESHOLDS = (0, 1, 2, 5, 10, 20)


def gate_check(out, cache):
    parts = [month_sample(cache, m)[0] for m in DEV]
    cfg = json.loads((out / "selection.json").read_text())
    controls = json.loads((out / "controls.json").read_text())
    scores = []
    matched = []
    for i, label in enumerate(("Dec", "Jan"), 1):
        b = parts[i]
        a, _ = split(parts[:i], b)
        x, z = features(a, b)
        q = estimates(a, b)
        ref = controls[label]["scores"]
        for k, seed in enumerate(SEEDS):
            p = fit(
                "mlp",
                cfg["config"]["mlp"],
                x,
                a["y"],
                z,
                epochs=cfg["epochs"],
                rng=seed,
            )[0]
            scores.append(
                [
                    float(
                        np.mean(abs(np.where(q["n"] >= v, q["original"], p) - b["y"]))
                    )
                    for v in THRESHOLDS
                ]
            )
            matched.append(
                [ref["lookup"][0]] + [ref[f"gate{t}"][k][0] for t in THRESHOLDS[1:]]
            )
    return dict(
        thresholds=THRESHOLDS,
        seeds=SEEDS,
        replay=scores,
        matched=matched,
        replay_mean=np.mean(scores, 0).tolist(),
        matched_mean=np.mean(matched, 0).tolist(),
    )


def june_check(out, cache):
    cap = json.loads((out / "cap.json").read_text())["selected"]
    db = ranked_history(cache)
    last = max(
        db.execute(f"select max(oa) from m{i}").fetchall()[0][0] for i in range(3)
    )
    b, sample, bounds = expanded_month(cache, "202506", np.datetime64(last))
    assert bounds["excluded"] == 0
    target = {k: b[k] for k in ["orig", "dest", "duration"]}
    target["row_id"] = np.arange(len(sample))
    days, idx = np.unique(b["day"], return_inverse=True)
    result = {}
    with (out / "cap_daily.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["history", "part", "day", "n", "fallback_abs_sum", "capped_abs_sum"]
        )
        for size, nums in SIZES.items():
            query = " union all ".join(
                f"select * from m{i}" + (f" where pos<={nums[i]}" if nums else "")
                for i in range(3)
            )
            db.execute("create or replace temp view history as " + query)
            count = db.execute("select count(*) from history").fetchall()[0][0]
            q = rules(db, target)
            d, r = q["original"], q["runtime_fallback"]
            c = correct(d, r, cap)
            e1, e2 = abs(r - b["y"]), abs(c - b["y"])
            row = dict(training=count, cap=cap)
            for label, mask in [
                ("sample", sample),
                ("additional", ~sample),
                ("expanded", np.ones_like(sample)),
            ]:
                row[label] = dict(
                    n=int(mask.sum()),
                    unmatched=int((mask & (q["n"] == 0)).sum()),
                    changes=int((mask & (r != c)).sum()),
                    runtime_fallback=float(e1[mask].mean()),
                    capped=float(e2[mask].mean()),
                    gain=interval(e1 - e2, b["day"], mask)[:3],
                )
                if label != "expanded":
                    n = np.bincount(idx[mask], minlength=len(days))
                    sums = [
                        np.bincount(idx[mask], weights=e[mask], minlength=len(days))
                        for e in [e1, e2]
                    ]
                    for day, k, x, y in zip(days, n, *sums):
                        writer.writerow([size, label, str(day)[:10], k, x, y])
            result[size] = row
            print(size, row["sample"]["gain"], row["expanded"]["gain"], flush=True)
    db.close()
    return result


if __name__ == "__main__":
    root, cache = Path("results"), Path("data")
    with threadpool_limits(limits=1, user_api="blas"):
        save(root / "june_history.json", june_check(root, cache))
        gate = gate_check(root, cache)
        print(
            "Replay shuffle",
            gate["replay_mean"],
            "matched shuffle",
            gate["matched_mean"],
        )
        save(root / "shuffle.json", gate)
