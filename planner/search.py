"""BFS, Greedy Best-First and A* on a boolean occupancy grid (True = free)."""
import heapq
from collections import deque
from math import sqrt

SQRT2 = sqrt(2)
MOVES4 = ((-1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (1, 0, 1.0))
MOVES8 = MOVES4 + ((-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2))


def zero(dr, dc):
    return 0.0


def manhattan(dr, dc):
    return dr + dc


def euclidean(dr, dc):
    return sqrt(dr * dr + dc * dc)


def octile(dr, dc):
    return max(dr, dc) + (SQRT2 - 1) * min(dr, dc)


def _neighbours(free, node, moves):
    h, w = len(free), len(free[0])
    r, c = node
    for dr, dc, cost in moves:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and free[nr][nc]:
            # a diagonal move may not cut the corner of an obstacle
            if dr and dc and not (free[r][nc] and free[nr][c]):
                continue
            yield (nr, nc), cost


def _path(parent, node):
    out = [node]
    while parent[node] is not None:
        node = parent[node]
        out.append(node)
    return out[::-1]


def bfs(free, start, goal, moves=MOVES4, trace=None):
    """Return (path or None, nodes_expanded). Goal is tested when expanded."""
    parent = {start: None}
    queue = deque([start])
    expanded = 0
    while queue:
        node = queue.popleft()
        expanded += 1
        if trace is not None:
            trace.append(node)
        if node == goal:
            return _path(parent, node), expanded
        for nxt, _ in _neighbours(free, node, moves):
            if nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)
    return None, expanded


def greedy(free, start, goal, moves=MOVES4, h=manhattan, trace=None):
    """Greedy Best-First: always expand the node with the smallest h."""
    gr, gc = goal
    parent = {start: None}
    heap = [(h(abs(start[0] - gr), abs(start[1] - gc)), 0, start)]
    count = expanded = 0
    while heap:
        node = heapq.heappop(heap)[2]
        expanded += 1
        if trace is not None:
            trace.append(node)
        if node == goal:
            return _path(parent, node), expanded
        for nxt, _ in _neighbours(free, node, moves):
            if nxt not in parent:
                parent[nxt] = node
                count += 1
                heapq.heappush(heap, (h(abs(nxt[0] - gr), abs(nxt[1] - gc)), count, nxt))
    return None, expanded


def astar(free, start, goal, moves=MOVES4, h=manhattan, tie_h=True, penalty=None, trace=None):
    """A* with an optional per-cell non-negative entry penalty.

    tie_h=True breaks equal-f ties towards smaller h; False breaks them FIFO.
    """
    gr, gc = goal
    g = {start: 0.0}
    parent = {start: None}
    h0 = h(abs(start[0] - gr), abs(start[1] - gc))
    heap = [(h0, h0 if tie_h else 0, 0, start)]
    closed = set()
    count = 0
    while heap:
        node = heapq.heappop(heap)[3]
        if node in closed:
            continue
        closed.add(node)
        if trace is not None:
            trace.append(node)
        if node == goal:
            return _path(parent, node), len(closed)
        for nxt, cost in _neighbours(free, node, moves):
            if nxt in closed:
                continue
            if penalty is not None:
                cost += penalty[nxt[0]][nxt[1]]
            ng = g[node] + cost
            if ng < g.get(nxt, float("inf")) - 1e-9:
                g[nxt] = ng
                parent[nxt] = node
                hv = h(abs(nxt[0] - gr), abs(nxt[1] - gc))
                count += 1
                # rounding makes equal f values tie despite floating-point noise
                heapq.heappush(heap, (round(ng + hv, 6), hv if tie_h else 0, count, nxt))
    return None, len(closed)


def path_length(path):
    return sum(SQRT2 if a[0] != b[0] and a[1] != b[1] else 1.0
               for a, b in zip(path, path[1:]))


def turns(path):
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    return sum(x != y for x, y in zip(steps, steps[1:]))
