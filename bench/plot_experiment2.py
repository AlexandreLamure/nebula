# Plots the light cluster build (3,456 clusters, as in nebula) for the plain loop, the first
# pool (v1) and the reworked pool (v2), back to back and with the caller busy between calls.
# Usage: python3 bench/plot_experiment2.py <results dir>, e.g. bench/results/linux-i7-5600u

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from plot_breakeven import SURFACE, TEXT, TEXT_SECONDARY, GRID, fmt_time, fmt_count

SERIES = [
    ("v1", "sequential", "Plain loop", "#2a78d6"),
    ("v1", "pool", "First pool (wakes all, waits for all)", "#eb6834"),
    ("v2", "pool", "Reworked pool (wakes per chunk, waits for items)", "#1baf7a"),
]

PANELS = [
    ("gap0", "Back to back"),
    ("gapbusy1000", "Caller busy for 1 ms between calls, workers idle"),
]


def load(results, gap, version):
    rows = {}
    with open(os.path.join(results, f"lights3456_{gap}_{version}.csv")) as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["mode"], []).append(r)
    return rows


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: plot_experiment2.py <results dir>")
    results = sys.argv[1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE, sharey=True)
    for ax, (gap, title) in zip(axes, PANELS):
        data = {v: load(results, gap, v) for v in ("v1", "v2")}
        for version, mode, label, color in SERIES:
            rs = data[version][mode]
            n = [int(r["lights"]) for r in rs]
            ax.fill_between(n, [float(r["p10_ns"]) for r in rs], [float(r["p90_ns"]) for r in rs],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(n, [float(r["median_ns"]) for r in rs], color=color, linewidth=2, marker="o",
                    markersize=4, label=label)

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_count))
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Point lights (3,456 clusters)", color=TEXT_SECONDARY, fontsize=9)
        ax.grid(True, which="major", color=GRID, linewidth=0.8)
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)

    axes[0].set_ylabel("Light assignment time (median, p10–p90 band)", color=TEXT_SECONDARY, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(results, f"experiment2.{ext}"), dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
