"""Run every planner on every scene and write per-scene and summary results."""
import argparse
import csv
import json
import platform
import statistics as st
import time
from functools import partial
from pathlib import Path

import numpy as np

from planner.grid import (GRID_H, GRID_W, clearance_map, find_scenes, load_mask,
                          occupancy_grid, start_and_goal)
from planner.search import (MOVES4, MOVES8, astar, bfs, euclidean, greedy,
                            manhattan, octile, path_length, turns, zero)

MAIN = {
    "BFS": bfs,
    "Greedy": greedy,
    "A*": astar,
}


def penalty_grid(clear, radius=4.0, weight=1.0):
    """Extra cost for cells closer than `radius` cells to an obstacle."""
    return (weight * np.clip(radius - clear, 0, None)).tolist()


def timed(fn, repeats):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t) * 1000)
    return result, st.median(times)


def check_path(path, free, start, goal, eight):
    assert path[0] == start and path[-1] == goal
    assert all(free[r][c] for r, c in path), "path enters a blocked cell"
    for a, b in zip(path, path[1:]):
        dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
        assert max(dr, dc) == 1 and (eight or dr + dc == 1), "illegal move"


def run(path_fn, free, start, goal, clear, repeats, eight=False):
    (path, nodes), ms = timed(partial(path_fn, free, start, goal), repeats)
    row = {"success": int(path is not None), "nodes": nodes, "time_ms": ms,
           "length": None, "min_clear": None, "mean_clear": None, "turns": None}
    if path is not None:
        check_path(path, free, start, goal, eight)
        d = [clear[p] for p in path]
        row.update(length=path_length(path), min_clear=float(min(d)),
                   mean_clear=float(np.mean(d)), turns=turns(path))
    return path, row


def summarise(rows, n_scenes):
    ok = [r for r in rows if r["success"]]
    out = {"success_rate": 100 * len(ok) / n_scenes, "n_success": len(ok), "n": n_scenes}
    for k in ("length", "nodes", "time_ms", "min_clear", "mean_clear", "turns"):
        out[k] = float(np.mean([r[k] for r in ok])) if ok else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", choices=["camvid", "idd-lite", "idd"], required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, help="evaluate only the first N scenes")
    ap.add_argument("--repeats", type=int, default=5, help="timing repeats")
    args = ap.parse_args()

    files = find_scenes(args.data, args.format)[: args.limit]
    if not files:
        raise SystemExit(f"No {args.format} annotation files found under {args.data}")
    masks = [load_mask(f, args.format) for f in files]
    n = len(files)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    variants = dict(MAIN)
    variants.update({
        "A* clearance": "clear",
        "A* h=0": partial(astar, h=zero),
        "A* Euclidean": partial(astar, h=euclidean),
        "A* FIFO ties": partial(astar, tie_h=False),
        "8: BFS": partial(bfs, moves=MOVES8),
        "8: Greedy": partial(greedy, moves=MOVES8, h=octile),
        "8: A*": partial(astar, moves=MOVES8, h=octile),
    })
    results = {k: [] for k in variants}
    scene_rows, skipped = [], 0
    for f, mask in zip(files, masks):
        raw, free_np = occupancy_grid(mask)
        sg = start_and_goal(free_np)
        if sg is None:                     # counts as a failure for every planner
            skipped += 1
            scene_rows.append({"scene": f.name, "planner": "all", "success": 0})
            continue
        start, goal = sg
        free, clear = free_np.tolist(), clearance_map(raw)
        lengths = {}
        for name, fn in variants.items():
            if fn == "clear":
                fn = partial(astar, penalty=penalty_grid(clear))
            _, row = run(fn, free, start, goal, clear, args.repeats, name.startswith("8:"))
            results[name].append(row)
            lengths[name] = row["length"]
            scene_rows.append({"scene": f.name, "planner": name, **row})
        # optimality checks
        for a in ("A*", "A* h=0", "A* Euclidean", "A* FIFO ties"):
            assert lengths[a] == lengths["BFS"], (f.name, a)
        if lengths["BFS"] is not None:
            assert lengths["Greedy"] >= lengths["BFS"]
            assert lengths["8: A*"] <= lengths["8: BFS"] + 1e-6

    with open(out / "per_scene.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scene", "planner", "success", "length", "nodes",
                                           "time_ms", "min_clear", "mean_clear", "turns"])
        w.writeheader()
        w.writerows(scene_rows)

    summary = {k: summarise(v, n) for k, v in results.items()}

    # per-scene paired statistics, A* against BFS
    pairs = [(a, b) for a, b in zip(results["A*"], results["BFS"]) if b["success"]]
    ratio = np.array([a["nodes"] / b["nodes"] for a, b in pairs])
    gl = np.array([g["length"] / b["length"] for g, b in
                   zip(results["Greedy"], results["BFS"]) if b["success"]])
    paired = {"node_ratio_median": float(np.median(ratio)),
              "node_ratio_q1": float(np.percentile(ratio, 25)),
              "node_ratio_q3": float(np.percentile(ratio, 75)),
              "astar_fewer_pct": float(100 * np.mean(ratio < 1)),
              "greedy_suboptimal_pct": float(100 * np.mean(gl > 1 + 1e-9)),
              "greedy_extra_mean_pct": float(100 * np.mean(gl - 1)),
              "greedy_extra_max_pct": float(100 * np.max(gl - 1))}

    # sensitivity to grid extraction settings (success rate and node counts)
    sens = []
    for label, shape, inflate, thr in [
            ("default", (90, 120), 1, 0.8), ("no inflation", (90, 120), 0, 0.8),
            ("inflation 2", (90, 120), 2, 0.8), ("threshold 0.5", (90, 120), 1, 0.5),
            ("threshold 1.0", (90, 120), 1, 1.0), ("grid 45x60", (45, 60), 1, 0.8),
            ("grid 180x240", (180, 240), 1, 0.8)]:
        a_rows, b_rows = [], []
        for mask in masks:
            raw, free_np = occupancy_grid(mask, shape, thr, inflate)
            sg = start_and_goal(free_np)
            if sg is None:
                continue
            free = free_np.tolist()
            for fn, store in ((astar, a_rows), (bfs, b_rows)):
                path, nodes = fn(free, *sg)
                store.append((path is not None, nodes))
        a_nodes = [x for ok, x in a_rows if ok]
        b_nodes = [x for ok, x in b_rows if ok]
        sens.append({"setting": label, "success_rate": 100 * len(b_nodes) / n,
                     "bfs_nodes": float(np.mean(b_nodes)), "astar_nodes": float(np.mean(a_nodes))})

    meta = {"format": args.format, "n_scenes": n, "no_start_goal": skipped,
            "grid": [GRID_H, GRID_W], "repeats": args.repeats,
            "python": platform.python_version(), "machine": platform.machine()}
    json.dump({"meta": meta, "summary": summary, "paired": paired, "sensitivity": sens},
              open(out / "summary.json", "w"), indent=2)

    print(f"{n} scenes ({skipped} without a valid start/goal)")
    print(f"{'planner':14}{'success%':>9}{'length':>9}{'nodes':>9}{'ms':>8}{'minclr':>8}{'turns':>7}")
    for k, s in summary.items():
        print(f"{k:14}{s['success_rate']:9.1f}{s['length']:9.1f}{s['nodes']:9.0f}"
              f"{s['time_ms']:8.2f}{s['min_clear']:8.2f}{s['turns']:7.1f}")
    print(paired)
    for s in sens:
        print(s)


if __name__ == "__main__":
    main()
