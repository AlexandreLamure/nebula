# Plots sequential vs pool culling time against object count.
# Usage: python3 bench/plot_breakeven.py <results dir>, e.g. bench/results/linux-i7-5600u
# (reads the CSVs there and writes the chart next to them)

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

RESULTS = sys.argv[1] if len(sys.argv) > 1 else None

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
COLORS = {"sequential": "#2a78d6", "pool": "#eb6834"}
LABELS = {"sequential": "Plain loop", "pool": "parallelFor"}
SCENES = {187: "forest", 1532: "Bistro"}


def load(name):
    rows = {}
    with open(os.path.join(RESULTS, name)) as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["mode"], []).append(r)
    return rows


def fmt_time(ns, _pos=None):
    if ns >= 1e6:
        return f"{ns / 1e6:g} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:g} µs"
    return f"{ns:g} ns"


def fmt_count(n, _pos=None):
    return f"{n / 1e6:g}M" if n >= 1e6 else (f"{n / 1e3:g}k" if n >= 1e3 else f"{n:g}")


def panel(ax, rows, title):
    for mode in ("sequential", "pool"):
        rs = rows[mode]
        n = [int(r["count"]) for r in rs]
        med = [float(r["median_ns"]) for r in rs]
        lo = [float(r["p10_ns"]) for r in rs]
        hi = [float(r["p90_ns"]) for r in rs]
        ax.fill_between(n, lo, hi, color=COLORS[mode], alpha=0.15, linewidth=0)
        ax.plot(n, med, color=COLORS[mode], linewidth=2, marker="o", markersize=4,
                label=LABELS[mode])
        # Direct label at the right end
        ax.annotate(LABELS[mode], (n[-1], med[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)

    for count, scene in SCENES.items():
        ax.axvline(count, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (3, 3)))
        ax.annotate(scene, (count, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -12),
                    textcoords="offset points", fontsize=8, color=TEXT_SECONDARY)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_count))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("Objects culled", color=TEXT_SECONDARY, fontsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)


def main():
    if RESULTS is None:
        sys.exit("Usage: plot_breakeven.py <results dir>")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, facecolor=SURFACE)
    panel(axes[0], load("breakeven_gap0.csv"), "Back to back (warm workers)")
    panel(axes[1], load("breakeven_gap1000.csv"), "1 ms sleep before each call (frame-like)")
    axes[0].set_ylabel("Time per call (median, p10–p90 band)", color=TEXT_SECONDARY, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(RESULTS, f"breakeven.{ext}"), dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
