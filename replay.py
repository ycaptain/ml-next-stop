"""Offline replay of a forecast already computed by the selected model."""

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import duckdb
from data import source


def run():
    p = argparse.ArgumentParser()
    p.add_argument(
        "row", type=int, nargs="?", default=1, help="one-based February sample number"
    )
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument(
        "--list", action="store_true", help="show 10 choices starting at row"
    )
    a = p.parse_args()
    model = json.loads((a.out / "selection.json").read_text())["model"]
    with (a.out / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    if not 1 <= a.row <= len(rows):
        p.error(f"Choose 1 to {len(rows)}")
    duckdb.read_parquet(str(source(a.cache, "nodes"))).create_view("nodes")
    names = dict(duckdb.sql("select op_id,op_name from nodes").fetchall())

    def name(num):
        return names.get(int(num), str(num))

    def route(r):
        return f"{r['pd'][:19].replace('T', ' ')}  Train {r['train_id']}  {name(r['orig'])} to {name(r['dest'])}"

    if a.list:
        for j in range(a.row, min(a.row + 10, len(rows) + 1)):
            print(j, route(rows[j - 1]))
        return
    r = rows[a.row - 1]
    print(route(r))
    day = dt.datetime.fromisoformat(r["day"]).date()
    duckdb.read_parquet(str(source(a.cache, "202502"))).create_view("events")
    stops = duckdb.execute(
        """select op_id,event_type,planned_ts from events
      where train_id=? and strptime(service_date,'%d%b%Y')::date=?
      and event_type in ('A','D') order by planned_ts,event_type,op_id""",
        [r["train_id"], day],
    ).fetchall()
    print("Scheduled calls  (A arrival, D departure)")
    for s, k, t in stops:
        print(
            ">" if t == dt.datetime.fromisoformat(r["pd"]) and k == "D" else " ",
            t.time(),
            k,
            name(s),
        )
    delay = float(r["delay"])
    change = float(r[model])
    forecast = dt.datetime.fromisoformat(r["pa"]) + dt.timedelta(
        seconds=round(delay + change)
    )
    print(
        f"Departed {r['od'][11:19]} ({delay:+.0f} s). Next stop scheduled {r['pa'][11:19]}."
    )
    print(
        f"{model.upper()} predicts {change:+.1f} s change. Expected arrival {forecast:%Y-%m-%d %H:%M:%S}."
    )
    if input("Reveal recorded arrival? [y/N] ").strip().lower() in {"y", "yes"}:
        print(
            f"Recorded {r['oa'][:19].replace('T', ' ')}. Absolute error {abs(change - float(r['y'])):.1f} s."
        )


if __name__ == "__main__":
    run()
