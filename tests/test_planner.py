import json
import random

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from planner.grid import load_mask, occupancy_grid
from planner.search import MOVES8, _neighbours, astar, bfs, greedy, octile, path_length


def reference(free, start, goal, moves):
    """Independent shortest-path length using SciPy's Dijkstra."""
    h, w = len(free), len(free[0])
    rows, cols, vals = [], [], []
    for r in range(h):
        for c in range(w):
            if free[r][c]:
                for (nr, nc), cost in _neighbours(free, (r, c), moves):
                    rows.append(r * w + c), cols.append(nr * w + nc), vals.append(cost)
    graph = csr_matrix((vals, (rows, cols)), shape=(h * w, h * w))
    return dijkstra(graph, indices=start[0] * w + start[1])[goal[0] * w + goal[1]]


def test_optimality_on_random_grids():
    rng = random.Random(0)
    for _ in range(300):
        free = [[rng.random() > 0.28 for _ in range(15)] for _ in range(12)]
        s, g = (11, 7), (0, 7)
        free[s[0]][s[1]] = free[g[0]][g[1]] = True
        ref = reference(free, s, g, ((-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1)))
        for fn in (bfs, astar, greedy):
            path, _ = fn(free, s, g)
            assert (path is None) == np.isinf(ref)
            if path and fn is not greedy:
                assert path_length(path) == ref
        path, _ = astar(free, s, g, moves=MOVES8, h=octile)
        ref8 = reference(free, s, g, MOVES8)
        assert (path is None) == np.isinf(ref8)
        if path:
            assert abs(path_length(path) - ref8) < 1e-6


def test_idd_polygon_loader(tmp_path):
    square = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    f = tmp_path / "a_gtFine_polygons.json"
    f.write_text(json.dumps({"imgWidth": 100, "imgHeight": 80, "objects": [
        {"label": "road", "polygon": square(0, 40, 99, 79)},
        {"label": "autorickshaw", "polygon": square(20, 50, 40, 70)}]}))
    m = load_mask(f, "idd")
    assert m[75, 5] and not m[60, 30] and not m[10, 10]


def test_inflation():
    mask = np.ones((90, 120), bool)
    mask[45, 60] = False
    raw, free = occupancy_grid(mask)
    assert (~raw).sum() == 1 and (~free).sum() == 9
