"""Plot the planned contrast and diagnose the most influential May pair."""

from pathlib import Path
import json
import duckdb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results")
history = json.loads((root / "history.json").read_text())["90k"]
june = json.loads((root / "june.json").read_text())
cap = json.loads((root / "cap.json").read_text())
history["jun"] = june
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(6.6, 2.3), gridspec_kw={"width_ratios": [1.1, 1]}
)
fig.subplots_adjust(left=0.085, right=0.98, top=0.79, bottom=0.25, wspace=0.38)
ax.axvspan(-0.73, 0, color="#eaf5f7")
ax.axvspan(0, 0.48, color="#fcf1e5")
ax.axvline(0, lw=0.8, color="#637380")
for i, m in enumerate(["jun", "may", "apr", "mar", "feb"]):
    v, lo, hi, _ = history[m]["all"]["neural_minus_runtime_fallback"]
    ax.errorbar(
        v,
        i,
        xerr=[[v - lo], [hi - v]],
        fmt="D" if m == "may" else "o",
        color="#00576d" if m == "may" else "#425667",
        lw=1.3,
        capsize=3,
        ms=4,
    )
ax.set(
    yticks=range(5),
    yticklabels=["Jun", "May", "Apr", "Mar", "Feb"],
    xlim=(-0.73, 0.48),
    ylim=(-0.45, 4.45),
    xticks=[-0.6, -0.3, 0, 0.3],
    xlabel="Neural − running time (s)",
)
ax.text(
    0.24,
    1.025,
    "Neural better",
    color="#00576d",
    transform=ax.transAxes,
    ha="center",
    size=8,
)
ax.text(
    0.79,
    1.025,
    "Time better",
    color="#9d3d05",
    transform=ax.transAxes,
    ha="center",
    size=8,
)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("Test MAE difference", pad=17, fontweight="bold", size=10)
v = cap["mean"]
k = v.index(min(v))
bx.set_axisbelow(True)
bx.grid(axis="y", lw=0.5, color="#d5dde0")
bx.plot(range(7), v, color="#00576d", marker="o", ms=4, lw=1.5)
bx.scatter(k, v[k], s=42, color="#ae4200", zorder=3)
bx.annotate(
    f"{v[k]:.2f} s",
    (k, v[k]),
    xytext=(12, 3),
    textcoords="offset points",
    color="#963f0d",
    weight="bold",
    size=8,
)
bx.set(
    xticks=range(7),
    xticklabels=[str(x) if x is not None else "∞" for x in cap["grid"]],
    xlabel="Correction limit (s)",
    ylim=(26.9, 27.9),
    yticks=[27.0, 27.2, 27.4, 27.6, 27.8],
)
bx.tick_params(axis="x", labelsize=8)
bx.set_title("Validation MAE (s)", pad=17, fontweight="bold", size=10)
bx.text(
    0.5,
    1.025,
    "Two forward folds",
    color="#425667",
    transform=bx.transAxes,
    ha="center",
    size=8,
)
fig.savefig(root / "contrast.pdf")
plt.close(fig)

# Exploratory. No row is removed from the primary result.
db = duckdb.connect()
db.execute("""create temp table gaps as
 select *,abs(neural-y)-abs(runtime_fallback-y) as gap from read_csv_auto('results/rules_may.csv')""")
record = db.sql("""with contributions as (
 select orig,dest,count(*) n,sum(gap) delta,avg(runtime_fallback) r,avg(y) actual
 from gaps where matches=0 group by orig,dest order by abs(delta) desc limit 1)
 select orig,dest,n,delta,r,actual,(select sum(gap) from gaps) as total,
 (select avg(gap) from gaps g where (g.orig,g.dest)<>(c.orig,c.dest)) as omit_pair,
 (select op_name from 'data/op_nodes.parquet' where op_id=c.orig) as origin,
 (select op_name from 'data/op_nodes.parquet' where op_id=c.dest) as destination
 from contributions c""")
result = dict(zip(record.columns, record.fetchall()[0]))
print("Post hoc May pair diagnostic", result)
(root / "influence.json").write_text(json.dumps(result, indent=2))
