from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _prim_rows(nodes: Sequence[int], rows: Sequence[Sequence[float]]) -> float:
    k = len(nodes)
    if k <= 1:
        return 0.0
    if k == 2:
        return float(rows[nodes[0]][nodes[1]])

    u = nodes[0]
    row_u = rows[u]
    rem = list(nodes[1:])
    min_w = [row_u[v] for v in rem]
    total = 0.0

    while rem:
        best_i = 0
        best_w = min_w[0]
        for i in range(1, len(rem)):
            w = min_w[i]
            if w < best_w:
                best_w = w
                best_i = i
        total += best_w
        u = rem[best_i]
        last = len(rem) - 1
        if best_i != last:
            rem[best_i] = rem[last]
            min_w[best_i] = min_w[last]
        rem.pop()
        min_w.pop()
        if rem:
            row_u = rows[u]
            for i in range(len(rem)):
                w = row_u[rem[i]]
                if w < min_w[i]:
                    min_w[i] = w
    return total


def mst_cost(nodes: Sequence[int], dist_matrix: np.ndarray) -> float:
    k = len(nodes)
    if k <= 1:
        return 0.0
    if k == 2:
        return float(dist_matrix[nodes[0], nodes[1]])
    if k <= 16:
        if isinstance(dist_matrix, np.ndarray):
            sub = dist_matrix[np.ix_(nodes, nodes)].tolist()
            return _prim_rows(range(k), sub)
        return _prim_rows(nodes, dist_matrix)

    idx = np.asarray(nodes, dtype=np.intp)
    sub = dist_matrix[np.ix_(idx, idx)]
    in_tree = np.zeros(k, dtype=bool)
    in_tree[0] = True
    min_edge = sub[0].astype(np.float64, copy=True)
    min_edge[0] = np.inf
    total = 0.0
    for _ in range(k - 1):
        u = int(np.argmin(min_edge))
        total += float(min_edge[u])
        in_tree[u] = True
        min_edge = np.minimum(min_edge, sub[u])
        min_edge[in_tree] = np.inf
    return total


def tsp_mst_heuristic(
    current: int,
    unvisited: Sequence[int],
    start: int,
    dist_matrix: np.ndarray,
) -> float:
    if not unvisited:
        return float(dist_matrix[current, start])
    mst = mst_cost(unvisited, dist_matrix)
    if isinstance(dist_matrix, np.ndarray):
        u_arr = np.asarray(unvisited, dtype=np.intp)
        to_unvisited = float(np.min(dist_matrix[current, u_arr]))
        to_start = float(np.min(dist_matrix[u_arr, start]))
    else:
        to_unvisited = min(float(dist_matrix[current][u]) for u in unvisited)
        to_start = min(float(dist_matrix[u][start]) for u in unvisited)
    return mst + to_unvisited + to_start
