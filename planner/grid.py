"""Dataset loading and occupancy-grid extraction."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

GRID_H, GRID_W = 90, 120                 # search grid (rows, cols)
CAMVID_DRIVABLE = (3,)                   # SegNet 11-class labels: 3 = road
IDD_LITE_DRIVABLE = (0,)                 # IDD level-1: 0 = drivable
IDD_DRIVABLE = {"road", "parking", "drivable fallback"}


def find_scenes(root, fmt):
    """Return a sorted list of annotation files under root."""
    root = Path(root)
    if fmt == "camvid":
        files = [p for d in ("trainannot", "valannot", "testannot")
                 for p in (root / d).glob("*.png")]
    elif fmt == "idd-lite":
        files = [p for p in root.rglob("*_label.png") if "inst" not in p.name]
    elif fmt == "idd":
        files = list(root.rglob("*_polygons.json"))
    else:
        raise ValueError(f"unknown format: {fmt}")
    return sorted(files)


def load_mask(path, fmt):
    """Binary drivable-area mask (True = drivable) at annotation resolution."""
    if fmt == "idd":
        ann = json.loads(Path(path).read_text())
        img = Image.new("L", (ann["imgWidth"], ann["imgHeight"]), 0)
        draw = ImageDraw.Draw(img)
        for obj in ann["objects"]:       # later polygons are drawn on top
            if obj.get("deleted") or len(obj["polygon"]) < 3:
                continue
            draw.polygon([tuple(p) for p in obj["polygon"]],
                         fill=int(obj["label"] in IDD_DRIVABLE))
        return np.array(img, dtype=bool)
    labels = np.array(Image.open(path))
    ids = CAMVID_DRIVABLE if fmt == "camvid" else IDD_LITE_DRIVABLE
    return np.isin(labels, ids)


def occupancy_grid(mask, shape=(GRID_H, GRID_W), min_drivable=0.8, inflate=1):
    """Return (raw_free, planning_free) boolean grids.

    A cell is free if at least `min_drivable` of its area is drivable.
    `planning_free` additionally removes cells within `inflate` cells
    (Chebyshev distance) of a blocked cell, as a vehicle safety margin.
    """
    h, w = shape
    frac = np.asarray(Image.fromarray(mask.astype(np.float32)).resize((w, h), Image.BOX))
    raw = frac >= min_drivable - 1e-6
    free = raw
    if inflate:
        free = ~ndimage.binary_dilation(~raw, np.ones((3, 3), bool), iterations=inflate)
    return raw, free


def clearance_map(raw_free):
    """Euclidean distance (cells) from each cell to the nearest blocked cell.

    The image border is not treated as an obstacle.
    """
    if raw_free.all():
        return np.full(raw_free.shape, float(max(raw_free.shape)))
    return ndimage.distance_transform_edt(raw_free)


def start_and_goal(free):
    """Choose start and goal WITHOUT checking that they are connected.

    start: free cell in the lowest free row, nearest the image centre column.
    goal : centre of the widest free run in the highest row that has a run of
           at least 3 cells (a look-ahead point as far up the road as possible).
    Returns None if either cannot be defined.
    """
    h, w = free.shape
    rows = np.flatnonzero(free[h // 2:].any(axis=1)) + h // 2
    if rows.size == 0:
        return None
    r = int(rows[-1])
    cols = np.flatnonzero(free[r])
    start = (r, int(cols[np.argmin(np.abs(cols - w // 2))]))
    for gr in range(start[0]):
        edges = np.diff(np.concatenate(([0], free[gr].astype(np.int8), [0])))
        a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if a.size and (b - a).max() >= 3:
            i = int(np.argmax(b - a))
            return start, (gr, int((a[i] + b[i] - 1) // 2))
    return None
