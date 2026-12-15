# Plots experiment 3: nebula's pool against a typical pool (std::function queue with futures)
# and OpenMP. Top: speedup over the plain loop on the light job (3,456 clusters).
# Bottom: time per call on the empty job, which is the dispatch cost alone.
# Usage: python3 bench/plot_experiment3.py <results dir>, e.g. bench/results/linux-i7-5600u

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from plot_breakeven import SURFACE, TEXT, TEXT_SECONDARY, GRID, fmt_time


def fmt_pow2(x, _):
    # 4096 -> 4k, 1048576 -> 1M
    if x >= 1 << 20:
        return f"{int(x) >> 20}M"
    if x >= 1 << 10:
        return f"{int(x) >> 10}k"
    return f"{int(x)}"


def pow2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_pow2))


# mode, label, color, line style
SERIES = [
    ("pool", "nebula's pool", "#1baf7a", "-"),
    ("typical", "Typical pool (std::function + futures)", "#eb6834", "-"),
    ("openmp", "OpenMP, default (spins when idle)", "#8a5cd6", "-"),
    ("openmp-passive", "OpenMP, OMP_WAIT_POLICY=passive", "#8a5cd6", "--"),
]
PLAIN = ("sequential", "Plain loop", "#2a78d6", "-")

COLUMNS = [
    ("gap0", "Back to back"),
    ("gapbusy1000", "Caller busy for 1 ms between calls"),
]


def load(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["mode"], []).append(r)
    return rows


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: plot_experiment3.py <results dir>")
    results = sys.argv[1]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4), facecolor=SURFACE)
    for col, (gap, title) in enumerate(COLUMNS):
        # Light job: speedup of each pool over the plain loop, same light count
        ax = axes[0][col]
        lights = load(os.path.join(results, f"lights3456_{gap}_exp3.csv"))
        plain = {r["lights"]: float(r["median_ns"]) for r in lights["sequential"]}
        ax.axhline(1.0, color=PLAIN[2], linewidth=2, label="Plain loop (1x)")
        for mode, label, color, dash in SERIES:
            rs = lights.get(mode, [])
            ax.plot([int(r["lights"]) for r in rs], [plain[r["lights"]] / float(r["median_ns"]) for r in rs],
                    color=color, linestyle=dash, linewidth=2, marker="o", markersize=4, label=label)
        pow2_axis(ax, [4, 16, 64, 256, 1024])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Point lights (3,456 clusters)", color=TEXT_SECONDARY, fontsize=9)
        style(ax, f"Light job, {title.lower()}")

        # Empty job: what one call costs when there is no work
        ax = axes[1][col]
        empty = load(os.path.join(results, f"empty_{gap}_exp3.csv"))
        for mode, label, color, dash in SERIES:
            rs = empty.get(mode, [])
            ax.plot([int(r["count"]) for r in rs], [float(r["median_ns"]) for r in rs],
                    color=color, linestyle=dash, linewidth=2, marker="o", markersize=4, label=label)
        pow2_axis(ax, [16, 256, 4096, 65536, 1 << 20])
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
        ax.set_xlabel("Items (each does nothing)", color=TEXT_SECONDARY, fontsize=9)
        style(ax, f"Empty job, {title.lower()}")

    axes[0][0].set_ylabel("Speedup over the plain loop (median)", color=TEXT_SECONDARY, fontsize=9)
    axes[1][0].set_ylabel("Time per call (median)", color=TEXT_SECONDARY, fontsize=9)
    axes[0][1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(results, f"experiment3.{ext}"), dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
