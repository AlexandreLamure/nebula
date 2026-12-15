# Plots experiment 5: where the pool beats a plain loop, across item count and cost per item.
# Each cell is the pool's speedup over the plain loop (median times), with a 1 ms busy gap.
# Rows: job shapes. Columns: how the pool's chunk size is chosen.
# Usage: python3 bench/plot_experiment5.py <results dir> [variant ...]

import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from plot_breakeven import SURFACE, TEXT, TEXT_SECONDARY

VARIANT_TITLES = {
    "count64": "Today: at least 64 items per chunk",
    "min1": "minGrain 1",
    "cost5us": "Chunks of about 5 µs of work",
    "cost20us": "Chunks of about 20 µs of work",
    "cost5us-nofloor": "About 5 µs per chunk, no 4-per-thread floor",
    "cost20us-nofloor": "About 20 µs per chunk, no 4-per-thread floor",
    "cut50-cost5us-nofloor": "Plain loop under 50 µs, else ~5 µs chunks, no floor",
    "cut50-cost5us-nofloor-w1": "Same, 1 worker (one thread per physical core)",
}
SHAPES = [
    ("even", "All items equal"),
    ("front", "First 2% of items cost 50x"),
]
COSTS = [10, 100, 1000, 10000, 100000]
COUNTS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536]

# Diverging: orange = pool slower, gray = same, blue = pool faster
CMAP = LinearSegmentedColormap.from_list("speedup", ["#eb6834", "#e8e7e3", "#2a78d6"])


def fmt_cost(ns):
    return f"{ns // 1000} µs" if ns >= 1000 else f"{ns} ns"


def fmt_count(n):
    return f"{n // 1024}k" if n >= 1024 else str(n)


def load(results, shape):
    times = {}
    with open(os.path.join(results, f"synthetic_{shape}_gapbusy1000_exp5.csv")) as f:
        for r in csv.DictReader(f):
            times[(r["variant"], int(r["cost_ns"]), int(r["count"]))] = float(r["median_ns"])
    return times


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: plot_experiment5.py <results dir> [variant ...]")
    results = sys.argv[1]
    variants = sys.argv[2:] or ["count64", "cost5us", "cut50-cost5us-nofloor"]

    data = {shape: load(results, shape) for shape, _ in SHAPES}
    speedups = [data[s][("sequential", c, n)] / data[s][(v, c, n)]
                for s in data for v in variants for c in COSTS for n in COUNTS
                if (v, c, n) in data[s] and ("sequential", c, n) in data[s]]
    top = max(2.0, max(speedups))
    norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=math.log2(top))  # log2 of the speedup

    fig, axes = plt.subplots(len(SHAPES), len(variants), figsize=(4.4 * len(variants), 3.6 * len(SHAPES)),
                             facecolor=SURFACE, squeeze=False)
    for row, (shape, shape_title) in enumerate(SHAPES):
        times = data[shape]
        for col, variant in enumerate(variants):
            ax = axes[row][col]
            grid = [[math.nan] * len(COUNTS) for _ in COSTS]
            for y, cost in enumerate(COSTS):
                for x, n in enumerate(COUNTS):
                    seq = times.get(("sequential", cost, n))
                    pool = times.get((variant, cost, n))
                    if seq and pool:
                        grid[y][x] = seq / pool
            ax.imshow([[math.log2(v) if not math.isnan(v) else math.nan for v in line] for line in grid],
                      cmap=CMAP, norm=norm, origin="lower", aspect="auto")
            for y in range(len(COSTS)):
                for x in range(len(COUNTS)):
                    v = grid[y][x]
                    if not math.isnan(v):
                        ax.text(x, y, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center",
                                fontsize=7, color=TEXT)
            ax.set_xticks(range(len(COUNTS)), [fmt_count(n) for n in COUNTS])
            ax.set_yticks(range(len(COSTS)), [fmt_cost(c) for c in COSTS])
            ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.set_facecolor(SURFACE)  # Cells skipped for time stay blank
            ax.set_title(f"{shape_title}\n{VARIANT_TITLES.get(variant, variant)}", loc="left", fontsize=9, color=TEXT)
            if row == len(SHAPES) - 1:
                ax.set_xlabel("Items per call", color=TEXT_SECONDARY, fontsize=9)
            if col == 0:
                ax.set_ylabel("Cost per item", color=TEXT_SECONDARY, fontsize=9)

    fig.text(0.01, 0.005, "Each cell: plain loop time / pool time (median, 1 ms busy gap). "
             "Blue: pool faster. Orange: pool slower. Blank: skipped, over 30 ms per call.\n"
             "Jobs under about 1 µs in total are below what the benchmark resolves (the 10 ns row, 1 to 64 items).",
             color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(results, f"experiment5.{ext}"), dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
