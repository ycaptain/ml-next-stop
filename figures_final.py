"""Figures 1 and 2 from saved validation paths and signed subgroup contrasts."""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

folder = Path("results")
blue, rust, slate = "#005c70", "#a4420d", "#3b5265"
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def finish(fig, name):
    fig.savefig(folder / name, metadata={"CreationDate": None})
    plt.close(fig)


def groups(data):
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 1.85))
    fig.subplots_adjust(left=0.065, right=0.987, bottom=0.18, top=0.80, wspace=0.17)
    for ax, key, title, limits, ticks in zip(
        axs,
        ["exact", "changed", "new"],
        ["Exact match", "Known pair, new time", "Unseen pair"],
        [(-0.25, 2.25), (-17, 2), (-8, 24)],
        [[0, 1, 2], [-15, -10, -5, 0], [-5, 0, 10, 20]],
    ):
        ax.axvline(0, color=slate, lw=0.9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ea", lw=0.6)
        for i, m in enumerate(["jun", "may", "apr", "mar", "feb"]):
            d, low, high = data[m][key]["gap"]
            ax.errorbar(
                d,
                i,
                xerr=[[d - low], [high - d]],
                fmt="o",
                capsize=2.5,
                lw=1.45,
                ms=4,
                color=blue if d < 0 else rust,
            )
        ax.set(xticks=ticks, xlim=limits, yticks=range(5), ylim=(-0.48, 4.48))
        ax.set_title(title, fontsize=9.3, pad=7, fontweight="bold")
        ax.set_yticklabels(["Jun", "May", "Apr", "Mar", "Feb"] if ax == axs[0] else [])
    finish(fig, "groups.pdf")


def curves(data):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 1.96), sharey=True)
    fig.subplots_adjust(left=0.084, right=0.97, bottom=0.22, top=0.79, wspace=0.12)
    x = np.arange(1, 101)
    for ax, name, title in zip(
        axs, ["replay", "matched"], ["Original shuffle", "Matched shuffle"]
    ):
        score = np.array(data[name]["curves"]).mean(1)
        avg = score.mean(0)
        k = avg.argmin()
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8e1e5", lw=0.6)
        ax.axvline(30, color=slate, linestyle="--", lw=1)
        ax.fill_between(x, score.min(0), score.max(0), color="#b4d6dd", alpha=0.76)
        ax.plot(x, avg, color=blue, lw=1.35)
        ax.scatter(k + 1, avg[k], s=25, color=rust, zorder=3)
        ax.set(xlim=(1, 100), xticks=[1, 15, 30, 50, 75, 100])
        ax.set_title(title, fontsize=9.5, pad=7, fontweight="bold")
        ax.text(
            0.97,
            0.93,
            f"Best at epoch {k + 1}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=rust,
            fontsize=8.7,
        )
    axs[0].set_ylabel("MAE (s)")
    finish(fig, "epochs.pdf")


if __name__ == "__main__":
    groups(json.loads((folder / "coverage.json").read_text()))
    curves(json.loads((folder / "long_run.json").read_text()))
