#!/usr/bin/env python3
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shared/plotting"))
from strict_gill_sans import enforce_gill_sans

PARTS = (
    ("distance_calculation", "Dist", "#BFD7E9"),
    ("read_cache", "Read", "#FDC2BB"),
    ("write_cache", "Write", "#E4D5E9"),
    ("other", "Other", "#FFFED5"),
)
STRATEGIES = ("With R/W locks", "Contention-free")
INK = "#162D42"


def read_sift(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["dataset"] == "SIFT-10M"]
    if sorted(r["strategy"] for r in rows) != sorted(STRATEGIES):
        raise ValueError(f"Expected one SIFT-10M row per strategy in {path}")
    return [{k: float(v) for k, v in r.items() if k not in ("dataset", "strategy")}
            for label in STRATEGIES for r in rows if r["strategy"] == label]


def write_counts(experiment: Path, destination: Path) -> None:
    counts = []
    for phase in ("timing", "profile"):
        raw = experiment / "raw" / phase / "sift10m/faiss_hnsw/cache-modes.csv"
        with raw.open(newline="") as stream:
            misses = {r["method"]: int(r["cache_queries"]) - int(r["cache_hits"])
                      for r in csv.DictReader(stream)}
        saved = misses["queue"] - misses["shared_cache"]
        counts.append((phase, misses["queue"], misses["shared_cache"], saved))
    with destination.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pass", "queue_consumer_misses", "lock_consumer_misses",
                         "consumer_distances_saved_with_locks"))
        writer.writerows(counts)


def panel(ax, rows, ceiling):
    ax.set_ylim(0, ceiling)
    ax.set_xlim(-.52, 1.52)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", color="#D5DEE3", linewidth=.6)
    ax.set_xticks([0, 1], ["R/W", "C-free"])
    ax.tick_params(length=0, pad=4, labelcolor=INK)
    for x, row in enumerate(rows):
        base = 0
        for key, _, color in PARTS:
            seconds = row[key]
            ax.bar(x, seconds, width=.56, bottom=base, color=color, edgecolor="black",
                   linewidth=.6, alpha=.8)
            if seconds >= .049 * ceiling:
                ax.text(x, base + seconds / 2, f"{seconds:.2f}", ha="center",
                        va="center", fontsize=9, color=INK)
            else:
                side = -1 if key == "read_cache" else 1
                ax.annotate(f"{seconds:.2f}", (x + side * .28, base + seconds / 2),
                            xytext=(side * 3, 0), textcoords="offset points", fontsize=8,
                            ha="left" if side > 0 else "right", va="center", color=INK)
            base += seconds
        ax.text(x, base + ceiling * .02, f"{row['tuning_time']:.2f}",
                ha="center", color=INK, weight="semibold", fontsize=10)


def render(destination: Path, datasets: list[tuple[str, list[dict]]]):
    comparison = len(datasets) == 2
    fig, axes = plt.subplots(1, len(datasets), squeeze=False, sharey=True,
                             figsize=(8, 5.1) if comparison else (3.55, 3.25))
    fig.subplots_adjust(left=.095 if comparison else .18, right=.976,
                        top=.78 if comparison else .86, bottom=.32 if comparison else .16,
                        wspace=.10)
    ceiling = 25 * math.ceil(max(r["tuning_time"] for _, rows in datasets for r in rows)
                             * 1.13 / 25)
    legend = [Patch(facecolor=c, alpha=.8, edgecolor="black", linewidth=.6, label=l)
              for _, l, c in PARTS]
    fig.legend(handles=legend, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, .926 if comparison else 1), fontsize=10,
               handlelength=.9, handletextpad=.35, columnspacing=.9)
    axes[0, 0].set_ylabel("Time (s)", color=INK)
    for ax, (name, rows) in zip(axes[0], datasets):
        panel(ax, rows, ceiling)
        if not comparison:
            ax.set_xlabel("(b)", weight="semibold")
            continue
        ax.set_title(name, color=INK, fontsize=12, weight="semibold", pad=8)
        s, q = rows
        metrics = [
            ("Distance change", q["distance_calculation"] - s["distance_calculation"]),
            ("Cache time saved", sum(s[k] - q[k] for k in ("read_cache", "write_cache"))),
            ("Build time saved", s["tuning_time"] - q["tuning_time"]),
        ]
        for i, (label, diff) in enumerate(metrics):
            y = -.23 - .098 * i
            ax.text(.05, y, label, transform=ax.transAxes, color=INK, fontsize=10)
            ax.text(.95, y, f"{diff:+.2f} s".replace("-", "−"), ha="right",
                    transform=ax.transAxes, color=INK, fontsize=10, weight="semibold")
    if comparison:
        fig.text(.5, .95, "Figure 13(b)     SIFT-10M time breakdown", ha="center",
                 fontsize=14, color=INK, weight="semibold")
        fig.text(.5, .037, "Switch from R/W locks to C-free. Components are estimated. "
                 "Totals come from unprofiled builds.", ha="center", fontsize=9, color=INK)
    for fmt in ("pdf", "png"):
        fig.savefig(destination.with_suffix("." + fmt), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Render a stand-alone Figure 13(b) and compare a completed run with the paper."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='Optional paper contention_free.csv')
    args = parser.parse_args()
    experiment = args.run_dir / "experiments/fig13"
    if json.loads((experiment / "manifest.json").read_text())["status"] != "complete":
        parser.error("Figure 13 collection has not finished")
    out = experiment / "figures"
    out.mkdir(exist_ok=True)
    enforce_gill_sans()
    write_counts(experiment, out / "fig13b-counts.csv")
    fresh = ("Reproduced", read_sift(experiment / "data/contention_free.csv"))
    render(out / "fig13b", [fresh])
    if args.reference:
        reference = ("Fall submission", read_sift(args.reference))
        render(out / "fig13b-comparison", [reference, fresh])
    print(f"Figure 13(b) saved in {out}")


if __name__ == "__main__":
    main()
