"""Create the report figures from per_scene.csv and one example scene."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from planner.grid import find_scenes, load_mask, occupancy_grid, start_and_goal
from planner.search import astar, bfs, greedy

ALGOS = [("BFS", bfs, "#0072B2", "-"), ("Greedy", greedy, "#D55E00", "--"),
         ("A*", astar, "#009E73", ":")]


def rgb_for(ann, fmt):
    """Find the photograph that belongs to an annotation file, if present."""
    s = str(ann)
    if fmt == "camvid":
        cands = [s.replace("annot/", "/")]
    else:
        base = s.replace("gtFine", "leftImg8bit")
        base = base.replace("_polygons.json", "").replace("_label.png", "")
        base = base.replace("_leftImg8bit", "")
        cands = [base + "_leftImg8bit" + e for e in (".png", ".jpg")]
    return next((c for c in cands if Path(c).exists()), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    rows = list(csv.DictReader(open(out / "per_scene.csv")))
    by = {}
    for r in rows:
        if r["success"] == "1":
            by.setdefault(r["planner"], {})[r["scene"]] = r
    plt.rcParams.update({"font.family": "serif", "font.size": 8})

    # example: median (by Greedy detour) among scenes where Greedy is 5-30 % longer
    cand = sorted((float(by["Greedy"][s]["length"]) / float(by["BFS"][s]["length"]), s)
                  for s in by["BFS"])
    pick = [s for x, s in cand if 1.05 <= x <= 1.3] or [cand[-1][1]]
    name = pick[len(pick) // 2]
    ann = next(f for f in find_scenes(a.data, a.format) if f.name == name)
    mask = load_mask(ann, a.format)
    raw, free = occupancy_grid(mask)
    start, goal = start_and_goal(free)

    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.0))
    rgb = rgb_for(ann, a.format)
    ax[0].imshow(Image.open(rgb) if rgb else mask, cmap="gray")
    ax[0].set_title("(a) Road scene" if rgb else "(a) Annotation mask")
    ax[1].imshow(mask, cmap="gray")
    ax[1].set_title("(b) Drivable-area mask")
    view = free.astype(float) + raw.astype(float)
    ax[2].imshow(view, cmap="gray")
    ax[2].set_title("(c) Grid with safety margin")
    for x in ax:
        x.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_pipeline.pdf", dpi=300, bbox_inches="tight", pad_inches=0.02)

    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.15))
    for x, (label, fn, colour, _) in zip(ax, ALGOS):
        trace = []
        path, n = fn(free.tolist(), start, goal, trace=trace)
        canvas = np.repeat((0.25 + 0.75 * free.astype(float))[..., None], 3, axis=2)
        for r, c in trace:
            canvas[r, c] = (0.62, 0.77, 0.92)
        x.imshow(canvas, interpolation="nearest")
        x.plot([p[1] for p in path], [p[0] for p in path], color=colour, lw=1.8)
        x.plot(start[1], start[0], "ko", ms=4)
        x.plot(goal[1], goal[0], "k*", ms=7)
        x.set_title(f"{label}: {n} expanded, length {len(path) - 1}")
        x.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_search.pdf", dpi=300, bbox_inches="tight", pad_inches=0.02)

    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    data = [[int(r["nodes"]) for r in by[l].values()] for l, *_ in ALGOS]
    ax.boxplot(data, tick_labels=[l for l, *_ in ALGOS], flierprops={"ms": 2})
    ax.set_yscale("log")
    ax.set_ylabel("Nodes expanded (log scale)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_nodes.pdf")
    print("example scene:", name)


if __name__ == "__main__":
    main()
