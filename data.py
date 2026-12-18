"""Build reproducible passenger-stop legs from RIDE Silver."""

import hashlib
import subprocess

import duckdb

ROOT = "https://huggingface.co/datasets/orailix/ride-silver/resolve/bfecc4ad665d59fd2acf3e1f37beba2a7f94ff74/events/"
HASH = {
    "202411": "c4a187263c25a6da5b3c8fabd595ad5bdf90a6d9b9b9c9fcd65308f22e62ceef",
    "202412": "d571332f0143862c3dd391424e9436e98db240f5bfd52410fdfdc647a99dff42",
    "202501": "0196cda5568ce3cdc82dd2ac8f1029061603fd629490ddb5dab73d8651aaf08d",
    "202502": "09c7fb7c5f4508ca76c3ce0c38f5bc6c49d7f4c1da8220eb6c4b941b4c5da49b",
    "202503": "c70a0f03245469bef75bc0a3450859a69cb2a92851ae139b96bf1bae6fee78f5",
    "202504": "cab1df204db8c7e325f03b418ee9545ac1df211c8fd49a741045e6b9938fb828",
    "202505": "4f85da365caafeaafa37d5615ca068af13af844c7897693ae0b17c81760f458c",
    "202506": "5b1205a11d7b214e65a20a3d2b23d4189a8ed44c14a164798f74da962688f816",
}
DEV = ("202411", "202412", "202501")
SIZES = dict(zip(DEV, (60000, 15000, 15000)))


def source(folder, month):
    folder.mkdir(exist_ok=True, parents=True)
    if month == "nodes":
        expected = "1a85522e5ba4d82731733226d1dd9016a629821ecdbc92f9ab27e895c7e5bf3b"
        f = folder / "op_nodes.parquet"
        url = ROOT.replace("/events/", "/static/") + f.name
    else:
        expected = HASH[month]
        f = folder / f"events_{month}.parquet"
        url = ROOT + f.name
    if not f.exists():
        tmp = f.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True
        )
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
            raise ValueError(tmp)
        tmp.replace(f)
    if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
        raise ValueError(f)
    return f


def leg_tables(folder, month):
    db = duckdb.connect(config={"threads": 4})
    db.read_parquet(str(source(folder, month))).create_view("events")
    db.execute("""create temp table stops as
       with seq as (
       select *, strptime(service_date,'%d%b%Y')::date as day,
          lag(observed_ts) over w as prev,
          lead(op_id) over w as dest, lead(event_type) over w as kind,
          lead(planned_ts) over w as pa, lead(observed_ts) over w as oa,
          lead(delay_sec) over w as ad,
          count(*) over (partition by service_date, train_id, planned_ts,event_type) as ties
       from events where event_type in ('A','D')
       window w as (partition by service_date,train_id order by planned_ts,event_type,op_id))
       select *, bool_or(prev>observed_ts or ties>1 or planned_ts is null or
          observed_ts is null or op_id is null or delay_sec is null or not isfinite(delay_sec)
          or delay_sec<>date_diff('second',planned_ts,observed_ts))
          over (partition by service_date,train_id) as bad
       from seq""")
    db.execute("""create temp table legs as
       select day,train_id,op_id as orig,dest,planned_ts as pd,pa,
       observed_ts as od,oa,delay_sec as delay,ad-delay_sec as y,
       date_diff('second',planned_ts,pa) as duration,bad
       from stops where event_type='D' and kind='A' """)
    db.execute("""create view clean as select * exclude(bad) from legs where not bad
       and orig<>dest and duration between 30 and 10800 and oa>od""")
    return db


def month_sample(folder, month):
    db = leg_tables(folder, month)
    n = SIZES.get(month, 30000)
    df = db.execute(
        """select * from (select * from clean
      order by md5(concat_ws('|',day,train_id,orig,dest,pd)) limit ?)
      order by day,train_id,pd""",
        [n],
    ).fetchnumpy()
    counts = db.execute("""select (select count(*) from events),count(*),
      count_if(bad),count_if(not bad),(select count(*) from clean),
      (select count(distinct (day,train_id)) from stops where bad) from legs""").fetchone()
    db.close()
    assert len(df["day"]) == n and all(
        str(k)[:7].replace("-", "") == month for k in df["day"].astype("datetime64[D]")
    )
    print(month, counts, flush=True)
    return df, counts
