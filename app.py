"""Streamlit demo: BFS vs Greedy Best-First vs A* on road-scene occupancy grids."""
import io
import json
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from planner.grid import clearance_map, load_mask, occupancy_grid, start_and_goal
from planner.search import (MOVES4, MOVES8, astar, bfs, euclidean, greedy,
                            manhattan, octile, path_length, turns, zero)

ROOT = Path(__file__).parent
COLOURS = {"BFS": (0, 114, 178), "Greedy": (213, 94, 0), "A*": (0, 158, 115)}

st.set_page_config(page_title="Road Scene Path Planner", layout="wide")


def render_grid(raw, free, trace, path, start, goal, colour, scale=6):
    img = np.full((*free.shape, 3), 55, np.uint8)       # blocked
    img[raw] = (150, 150, 150)                          # safety margin
    img[free] = (255, 255, 255)
    for r, c in trace:
        img[r, c] = (158, 197, 235)
    out = Image.fromarray(img).resize((free.shape[1] * scale, free.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(out)
    pt = lambda p: ((p[1] + 0.5) * scale, (p[0] + 0.5) * scale)
    if path and len(path) > 1:
        draw.line([pt(p) for p in path], fill=colour, width=scale)
    for p, fill in ((start, (0, 0, 0)), (goal, (220, 0, 0))):
        x, y = pt(p)
        draw.ellipse([x - scale, y - scale, x + scale, y + scale], fill=fill)
    return out


def overlay(photo, paths, shape):
    out = photo.convert("RGB").resize((960, round(960 * photo.height / photo.width)))
    draw = ImageDraw.Draw(out)
    sy, sx = out.height / shape[0], out.width / shape[1]
    widths = {"BFS": 13, "Greedy": 8, "A*": 4}          # nested so overlaps stay visible
    for name, path in paths.items():
        if path and len(path) > 1:
            draw.line([((c + 0.5) * sx, (r + 0.5) * sy) for r, c in path],
                      fill=COLOURS[name], width=widths[name], joint="curve")
    return out


st.title("Heuristic Path Planner for Unstructured Road Scenes")
st.caption("P31 · SIH26037 · Drivable-area mask → occupancy grid → BFS, Greedy Best-First and A*")

with st.sidebar:
    st.header("Scene")
    source = st.radio("Source", ["Sample scene", "Upload annotation"])
    photo = mask = None
    if source == "Sample scene":
        names = sorted(p.name for p in (ROOT / "sample_data/labels").glob("*.png"))
        name = st.selectbox("Frame (CamVid)", names,
                            index=names.index("0016E5_04530.png") if "0016E5_04530.png" in names else 0)
        mask = load_mask(ROOT / "sample_data/labels" / name, "camvid")
        photo = Image.open(ROOT / "sample_data/images" / name)
    else:
        fmt = st.selectbox("Annotation format", ["idd", "idd-lite", "camvid"],
                           format_func={"idd": "IDD polygons (.json)", "idd-lite": "IDD Lite label (.png)",
                                        "camvid": "CamVid label (.png)"}.get)
        up = st.file_uploader("Annotation file", type=["json"] if fmt == "idd" else ["png"])
        pic = st.file_uploader("Matching photo (optional)", type=["png", "jpg", "jpeg"])
        st.caption("A label file is required. This project has no segmentation model, "
                   "so a photo alone cannot be planned on.")
        if up:
            try:
                data = up.getvalue()
                if fmt == "idd":
                    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
                        fh.write(data)
                    mask = load_mask(fh.name, fmt)
                    Path(fh.name).unlink()
                else:
                    mask = load_mask(io.BytesIO(data), fmt)
                    if mask.ndim != 2:
                        raise ValueError("the label PNG must be single-channel class IDs")
                photo = Image.open(pic) if pic else None
            except Exception as err:
                mask = None
                st.error(f"Could not read that file: {err}")

    st.header("Grid")
    cols = st.select_slider("Resolution (columns × rows)", [60, 120, 180], 120,
                            format_func=lambda w: f"{w} × {w * 3 // 4}")
    threshold = st.slider("Drivable fraction for a free cell", 0.5, 1.0, 0.8, 0.05)
    inflate = st.slider("Safety margin (cells)", 0, 4, 1)

    st.header("Search")
    eight = st.radio("Moves", ["4-connected", "8-connected"]) == "8-connected"
    if eight:
        hname, h = "Octile", octile
    else:
        hname = st.selectbox("A* heuristic", ["Manhattan", "Euclidean", "Zero"])
        h = {"Manhattan": manhattan, "Euclidean": euclidean, "Zero": zero}[hname]
    tie = st.checkbox("A* breaks ties towards the goal", True)
    weight = st.slider("A* obstacle-clearance penalty", 0.0, 3.0, 0.0, 0.5)

live, results = st.tabs(["Live planner", "Full evaluation"])

with live:
    if mask is None:
        st.info("Upload an annotation file to begin.")
    else:
        shape = (cols * 3 // 4, cols)
        raw, free = occupancy_grid(mask, shape, threshold, inflate)
        sg = start_and_goal(free)
        if sg is None:
            st.error("No valid start and goal on this grid. Lower the safety margin or threshold.")
        else:
            start, goal = sg
            if st.checkbox("Set the goal manually"):
                a, b = st.columns(2)
                gr = a.slider("Goal row", 0, shape[0] - 1, goal[0])
                gc = b.slider("Goal column", 0, shape[1] - 1, goal[1])
                goal = (gr, gc)
                if not free[goal]:
                    st.warning("The goal is on a blocked cell, so no path can reach it.")
            moves = MOVES8 if eight else MOVES4
            clear = clearance_map(raw)
            penalty = (weight * np.clip(4 - clear, 0, None)).tolist() if weight else None
            planners = {
                "BFS": partial(bfs, moves=moves),
                "Greedy": partial(greedy, moves=moves, h=octile if eight else manhattan),
                "A*": partial(astar, moves=moves, h=h, tie_h=tie, penalty=penalty),
            }
            grid = free.tolist()
            paths, traces, table = {}, {}, []
            for name, fn in planners.items():
                t = time.perf_counter()
                path, nodes = fn(grid, start, goal)
                ms = (time.perf_counter() - t) * 1000
                traces[name] = []
                fn(grid, start, goal, trace=traces[name])
                paths[name] = path
                table.append({
                    "Planner": name, "Path found": "Yes" if path else "No",
                    "Path length (cells)": round(path_length(path), 1) if path else None,
                    "Nodes expanded": nodes, "Time (ms)": round(ms, 2),
                    "Min clearance (cells)": round(float(min(clear[p] for p in path)), 2) if path else None,
                    "Turns": turns(path) if path else None})

            st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
            if paths["BFS"] and paths["A*"]:
                saved = 100 * (1 - table[2]["Nodes expanded"] / table[0]["Nodes expanded"])
                st.markdown(f"**A\\* expanded {saved:.1f}% fewer nodes than BFS** "
                            f"(heuristic: {hname}).")

            progress = st.slider("Replay the search (% of each planner's expansions)", 0, 100, 100)
            for col, (name, trace) in zip(st.columns(3), traces.items()):
                shown = trace[: round(len(trace) * progress / 100)]
                col.image(render_grid(raw, free, shown, paths[name] if progress == 100 else None,
                                      start, goal, COLOURS[name]),
                          caption=f"{name}: {len(shown)} of {len(trace)} nodes", width="stretch")
            st.caption("White: free · grey: safety margin · dark: not drivable · "
                       "light blue: expanded · black dot: start · red dot: goal")
            if photo is not None:
                st.subheader("Paths on the road scene")
                st.image(overlay(photo, paths, shape), width="stretch",
                         caption="Blue: BFS · orange: Greedy · green: A* (image-plane paths)")

with results:
    d = json.loads((ROOT / "results/summary.json").read_text())
    st.subheader(f"{d['meta']['n_scenes']} annotated scenes ({d['meta']['format']})")
    frame = pd.DataFrame(d["summary"]).T[
        ["success_rate", "length", "nodes", "time_ms", "min_clear", "turns"]].astype(float)
    frame.columns = ["Success %", "Length", "Nodes", "Time (ms)", "Min clearance", "Turns"]
    st.dataframe(frame.round(2), width="stretch")
    st.bar_chart(frame.loc[["BFS", "Greedy", "A*"], "Nodes"], y_label="Mean nodes expanded")
    st.caption("Measured on CamVid (Cambridge, UK), not the India Driving Dataset. "
               "Timings are from the evaluation machine.")
