# Plots experiment 4: time per call against the chunk size the pool hands out, with the
# shared counters in the default layout and on their own cache lines (alignas(64)).
# A star marks the chunk size the pool picks by itself.
# Usage: python3 bench/plot_experiment4.py <results dir>, e.g. bench/results/linux-i7-5600u

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from plot_breakeven import SURFACE, TEXT, TEXT_SECONDARY, GRID, fmt_time
from plot_experiment3 import pow2_axis, style

LAYOUTS = [
    ("default", "Counters packed together", "#1baf7a", "-"),
    ("aligned", "Counters on their own cache lines (alignas(64))", "#eb6834", "--"),
]
PLAIN_COLOR = "#2a78d6"
COUNT = 3456
BENCH_MIN_GRAIN = 32  # bench_threadpool's default --grain

COLUMNS = [
    ("gap0", "back to back"),
    ("gapbusy1000", "caller busy for 1 ms between calls"),
]


def auto_grain(workers):
    # Same formula as ThreadPool::parallelFor
    threads = workers + 1
    return max(BENCH_MIN_GRAIN, -(-COUNT // (threads * 4)))


def panel(ax, rows, plain_ns, log_y):
    for layout, label, color, dash in LAYOUTS:
        rs = [r for r in rows if r["layout"] == layout]
        fixed = sorted((int(r["grain"]), float(r["median_ns"])) for r in rs if r["grain"] != "auto")
        ax.plot([g for g, _ in fixed], [t for _, t in fixed], color=color, linestyle=dash, linewidth=2,
                marker="o", markersize=4, label=label)
        auto = [r for r in rs if r["grain"] == "auto"]
        if auto:
            ax.plot([auto_grain(int(auto[0]["workers"]))], [float(auto[0]["median_ns"])], color=color,
                    marker="*", markersize=13, linestyle="none")
    if plain_ns is not None:
        ax.axhline(plain_ns, color=PLAIN_COLOR, linewidth=2, label="Plain loop")
    pow2_axis(ax, [1, 4, 16, 64, 256, 864])
    if log_y:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
    ax.set_xlabel("Items per chunk (3,456 items)", color=TEXT_SECONDARY, fontsize=9)


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: plot_experiment4.py <results dir>")
    results = sys.argv[1]

    fig, axes = plt.subplots(3, 2, figsize=(11, 12), facecolor=SURFACE)
    for col, (gap, title) in enumerate(COLUMNS):
        lights = load(os.path.join(results, f"grain_lights3456_{gap}_exp4.csv"))
        for row, n in enumerate(("32", "512")):
            rs = [r for r in lights if r["lights"] == n]
            plain = [float(r["median_ns"]) for r in rs if r["mode"] == "sequential"]
            panel(axes[row][col], [r for r in rs if r["mode"] == "pool"], plain[0] if plain else None, False)
            style(axes[row][col], f"Light job, {n} lights, {title}")

        empty = load(os.path.join(results, f"grain_empty3456_{gap}_exp4.csv"))
        panel(axes[2][col], empty, None, True)
        style(axes[2][col], f"Empty job, {title}")

    for row in range(3):
        axes[row][0].set_ylabel("Time per call (median)", color=TEXT_SECONDARY, fontsize=9)
    axes[1][1].legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1.0, 0.72))
    fig.text(0.01, 0.003, "Star: the chunk size the pool picks by itself.", color=TEXT_SECONDARY, fontsize=9)
    fig.tight_layout(rect=(0, 0.01, 1, 1))
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(results, f"experiment4.{ext}"), dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
