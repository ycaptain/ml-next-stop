"""Vary historical coverage. Pair each rule on identical test rows."""

import csv
import json
from pathlib import Path

import duckdb
import numpy as np
from data import DEV, leg_tables, month_sample
from train import features, fit, save
from threadpoolctl import threadpool_limits

SIZES = {
    "90k": (60000, 15000, 15000),
    "30k": (20000, 5000, 5000),
    "270k": (180000, 45000, 45000),
    "810k": (540000, 135000, 135000),
    "balanced": (30000, 30000, 30000),
    "full": None,
}


def ranked_history(cache):
    db = duckdb.connect(config={"threads": 4})
    for i, m in enumerate(DEV):
        src = leg_tables(cache, m)
        # Hash in SQL before conversion. A DATE converted via NumPy can
        # become a TIMESTAMP, which changes its string and hence the sample.
        part = src.execute("""select *,row_number() over
          (order by md5(concat_ws('|',day,train_id,orig,dest,pd))) as pos
          from clean""").fetchnumpy()
        db.register("part", part)
        db.execute(f"create temp table m{i} as select * from part")
        db.unregister("part")
        src.close()
    return db


def rules(db, target):
    # y + duration is the observed running time on a training leg.
    db.register("target", target)
    q = db.execute("""with
      exact as (select orig,dest,duration,count(*) as support,median(y) as pred
        from history group by all),
      pairs as (select orig,dest,median(y) as delta,median(y+duration) as rt
        from history group by all)
      select row_id,coalesce(support,0) as n,(delta is null) as new_pair,
      coalesce(pred,delta,g) as original,coalesce(pred,rt-duration,g) as runtime_fallback
      from target left join exact using(orig,dest,duration)
      left join pairs using(orig,dest)
      cross join (select median(y) as g from history)
      order by row_id""").fetchnumpy()
    return q


def interval(diff, days, mask):
    unique, index = np.unique(days, return_inverse=True)
    ix = np.random.default_rng(6140).integers(len(unique), size=(10000, len(unique)))
    n = np.bincount(index, weights=mask)
    total = np.bincount(index, weights=mask * diff)
    size = n[ix].sum(1)
    boot = total[ix].sum(1)[size > 0] / size[size > 0]
    return [
        float(diff[mask].mean()),
        *np.percentile(boot, [2.5, 97.5]).tolist(),
        int((total > 0).sum()),
    ]


def summarize(b, n, new, pred):
    masks = {
        "all": np.ones(len(n), bool),
        "miss": n == 0,
        "seen": (n == 0) & ~new,
        "new": new,
    }
    err = {key: abs(v - b["y"]) for key, v in pred.items()}
    result = {}
    for label, mask in masks.items():
        stats = {}
        for name, e in err.items():
            stats[name] = [
                float(e[mask].mean()),
                float(np.sqrt(np.mean(e[mask] ** 2))),
                int((e[mask] > 300).sum()),
            ]
        result[label] = dict(n=int(mask.sum()), scores=stats)
        if "neural" in pred:
            result[label]["neural_minus_runtime_fallback"] = interval(
                err["neural"] - err["runtime_fallback"], b["day"], mask
            )
    return result


def run(out, cache):
    choice = json.loads((out / "selection.json").read_text())
    tests = {
        m: month_sample(cache, "20250" + str(i))[0]
        for i, m in enumerate(("feb", "mar", "apr", "may"), 2)
    }
    db = ranked_history(cache)
    audit = {}
    for size, nums in SIZES.items():
        query = " union all ".join(
            f"select * from m{i}" + (f" where pos<={nums[i]}" if nums else "")
            for i in range(3)
        )
        db.execute("create or replace temp view history as " + query)
        count, last = db.execute("select count(*),max(oa) from history").fetchall()[0]
        assert (
            last
            < min(np.min(d["od"]) for d in tests.values())
            .astype("datetime64[us]")
            .item()
        )
        if nums:
            assert count == sum(nums)
        audit[size] = dict(n=count)
        names = list(tests) if size == "90k" else ["apr", "may"]
        models = {}
        if size in ("30k", "90k", "270k"):
            a = db.execute(
                "select * from history order by day,train_id,pd"
            ).fetchnumpy()
            if size == "90k":
                for i, m in enumerate(DEV):
                    ref = month_sample(cache, m)[0]
                    lo = sum(nums[:i])
                    for k, arr in ref.items():
                        np.testing.assert_array_equal(a[k][lo : lo + len(arr)], arr)
            together = {
                k: np.concatenate([tests[m][k] for m in names]) for k in tests["may"]
            }
            x, z = features(a, together)
            yhat = fit(
                "mlp", choice["config"]["mlp"], x, a["y"], z, epochs=choice["epochs"]
            )[0]
            models = dict(zip(names, np.split(yhat, len(names))))
            del a, x, z
        for m in names:
            b = tests[m]
            rows = {k: b[k] for k in ("orig", "dest", "duration")}
            rows["row_id"] = np.arange(len(b["y"]))
            q = rules(db, rows)
            n, new = q["n"], q["new_pair"]
            pred = {k: q[k] for k in ("original", "runtime_fallback")}
            if m in models:
                pred["mlp"] = models[m]
                if size == "90k":
                    pred["neural"] = np.where(n == 0, models[m], q["original"])
            result = summarize(b, n, new, pred)
            audit[size][m] = result
            print(size, m, result["miss"]["n"], result["all"], flush=True)
            if size == "90k":
                with (out / f"rules_{m}.csv").open("w", newline="") as file:
                    w = csv.writer(file)
                    w.writerow([*b, "matches", "new_pair", *pred])
                    w.writerows(zip(*b.values(), n, new, *pred.values()))
            else:
                np.savez_compressed(
                    out / f"{size}_{m}.npz", matches=n, new_pair=new, **pred
                )
        save(out / "history.json", audit)
    db.close()


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run(Path("results"), Path("data"))
