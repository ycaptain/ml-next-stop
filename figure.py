"""Render support-stratified differences for the existing March sample."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

folder = Path("results")
data = json.loads((folder / "paired.json").read_text())["March"]["support"]
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
    }
)
fig, ax = plt.subplots(figsize=(6.45, 2.65))
fig.subplots_adjust(left=0.22, bottom=0.26, right=0.98, top=0.82)
ax.axvline(0, color="#495662", lw=1.2, zorder=1)
ax.axvspan(-14, 0, facecolor="#f0f8fa")
ax.axvspan(0, 5, facecolor="#fff6ee")
for i, (name, row) in enumerate(data.items()):
    value, lo, hi = row["MLP_minus_lookup_s"]
    color = ("#005c73", "#555b63", "#a84109", "#a84109")[i]
    ax.errorbar(
        value,
        3 - i,
        xerr=[[value - lo], [hi - value]],
        capsize=4,
        color=color,
        lw=1.65,
        marker=["o", "s", "D", "D"][i],
        markersize=5,
    )
    ax.text(
        value,
        3 - i + 0.23,
        f"{value:+.2f}",
        color=color,
        ha="center",
        va="bottom",
        size=9,
    )
    ax.text(
        -14.5,
        3 - i,
        f"{name.replace('-', '–'):>4}   ({row['n']:,})",
        ha="right",
        va="center",
        size=9,
    )
ax.text(-14.4, 3.94, "Matches (legs)", ha="right", weight="bold", fontsize=9)
ax.text(
    -7,
    3.94,
    "MLP has lower error",
    ha="center",
    weight="bold",
    color="#005c73",
    fontsize=9,
)
ax.text(
    2.55, 3.94, "Lookup better", ha="center", weight="bold", color="#a84109", fontsize=9
)
ax.set(
    xticks=np.arange(-14, 5, 2),
    yticks=[],
    xlim=(-14, 5),
    ylim=(-0.45, 3.72),
    xlabel="March MAE difference in seconds (MLP − duration lookup)",
)
ax.tick_params(axis="x", labelsize=9)
fig.savefig(folder / "support.pdf")
fig.savefig(folder / "support.png", dpi=175)
