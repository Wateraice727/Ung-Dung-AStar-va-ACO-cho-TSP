from __future__ import annotations

import heapq
import math
import time
import tracemalloc
from collections.abc import Callable

from core.metrics import RunResult, compute_gap, tour_length
from core.tsp import TSPInstance

from .heuristics import _prim_rows

StepCallback = Callable[[int, int, list[int], float], None]
StopCheck = Callable[[], bool]


def _begin_trace() -> bool:
    if tracemalloc.is_tracing():
        return False
    tracemalloc.start()
    return True


def _end_trace(started: bool) -> float:
    _, peak = tracemalloc.get_traced_memory()
    if started:
        tracemalloc.stop()
    return peak / 1024.0


def _trivial_result(
    algorithm: str,
    instance: TSPInstance,
    start: int,
    step_callback: StepCallback | None,
) -> RunResult:
    if instance.n > 0 and not (0 <= start < instance.n):
        raise ValueError(f"start must be in [0, {instance.n - 1}], got {start}")
    tour = [start] if instance.n == 1 else []
    length = 0.0
    gap_pct = compute_gap(length, instance.optimal_length) if instance.n == 1 else None
    if step_callback is not None:
        step_callback(0, 0, tour, length)
    return RunResult(
        algorithm=algorithm,
        dataset=instance.name,
        tour=tour,
        length=length,
        optimal_length=instance.optimal_length,
        gap_pct=gap_pct,
        runtime_s=0.0,
        peak_memory_kb=0.0,
        nodes_expanded=0,
        max_frontier=0,
        timed_out=False,
        optimal_proved=algorithm != "greedy",
    )


def _reconstruct_path(
    last_u: int,
    mask: int,
    start_bit: int,
    parent: dict[int, int],
    shift: int,
) -> list[int]:
    path = [last_u]
    cur = last_u
    m = mask
    while m != start_bit:
        prev = parent[(m << shift) | cur]
        m ^= 1 << cur
        cur = prev
        path.append(cur)
    path.reverse()
    return path


def _reconstruct_greedy(
    cur_id: int,
    state_nodes: list[int],
    state_parents: list[int],
) -> list[int]:
    path: list[int] = []
    idx = cur_id
    while idx >= 0:
        path.append(state_nodes[idx])
        idx = state_parents[idx]
    path.reverse()
    return path


def run_ucs(
    instance: TSPInstance,
    start: int = 0,
    time_limit_s: float = 300.0,
    step_callback: StepCallback | None = None,
    stop_check: StopCheck | None = None,
) -> RunResult:
    n = instance.n
    if n < 2:
        return _trivial_result("ucs", instance, start, step_callback)
    if not (0 <= start < n):
        raise ValueError(f"start must be in [0, {n - 1}], got {start}")

    rows = instance.dist_matrix.tolist()
    full_mask = (1 << n) - 1
    start_bit = 1 << start
    shift = max(1, n.bit_length())
    node_mask = (1 << shift) - 1
    cb_interval = 1 if n <= 10 else 25
    inf = math.inf

    started_trace = _begin_trace()
    t0 = time.perf_counter()
    nodes_expanded = 0
    max_frontier = 1
    timed_out = False
    tour: list[int] = []
    length = inf
    best_complete = inf
    heap: list[tuple[float, int]] = []

    try:
        start_state = (start_bit << shift) | start
        best_g: dict[int, float] = {start_state: 0.0}
        parent: dict[int, int] = {}
        # Negative state encodes a closed terminal tour ending at -(state + 1), breaking g-ties in favor of goals.
        heap = [(0.0, start_state)]

        while heap:
            if (nodes_expanded & 63) == 0:
                if (stop_check is not None and stop_check()) or (
                    time.perf_counter() - t0 >= time_limit_s
                ):
                    timed_out = True
                    break

            g, state = heapq.heappop(heap)
            if state < 0:
                last_u = -state - 1
                tour = _reconstruct_path(last_u, full_mask, start_bit, parent, shift)
                length = float(tour_length(tour, instance.dist_matrix))
                break

            if g > best_g[state]:
                continue

            nodes_expanded += 1
            u = state & node_mask
            mask = state >> shift

            if step_callback is not None and nodes_expanded % cb_interval == 0:
                partial = _reconstruct_path(u, mask, start_bit, parent, shift)
                step_callback(nodes_expanded, len(heap), partial, best_complete)

            if mask == full_mask:
                total_g = g + rows[u][start]
                if total_g < best_complete:
                    best_complete = total_g
                heapq.heappush(heap, (total_g, -(u + 1)))
            else:
                row_u = rows[u]
                m = full_mask ^ mask
                while m:
                    bit = m & -m
                    v = bit.bit_length() - 1
                    m ^= bit
                    next_g = g + row_u[v]
                    next_state = ((mask | bit) << shift) | v
                    if next_g < best_g.get(next_state, inf):
                        best_g[next_state] = next_g
                        parent[next_state] = u
                        heapq.heappush(heap, (next_g, next_state))

            if len(heap) > max_frontier:
                max_frontier = len(heap)

        runtime_s = time.perf_counter() - t0
    finally:
        peak_memory_kb = _end_trace(started_trace)

    optimal_proved = (not timed_out) and bool(tour)
    if not optimal_proved:
        tour = []
        length = inf
    gap_pct = None if timed_out else compute_gap(length, instance.optimal_length)

    if step_callback is not None:
        step_callback(nodes_expanded, len(heap), tour, length)

    return RunResult(
        algorithm="ucs",
        dataset=instance.name,
        tour=tour,
        length=length,
        optimal_length=instance.optimal_length,
        gap_pct=gap_pct,
        runtime_s=runtime_s,
        peak_memory_kb=peak_memory_kb,
        nodes_expanded=nodes_expanded,
        max_frontier=max_frontier,
        timed_out=timed_out,
        optimal_proved=optimal_proved,
    )


def run_greedy_bfs(
    instance: TSPInstance,
    start: int = 0,
    time_limit_s: float = 300.0,
    step_callback: StepCallback | None = None,
    stop_check: StopCheck | None = None,
) -> RunResult:
    n = instance.n
    if n < 2:
        return _trivial_result("greedy", instance, start, step_callback)
    if not (0 <= start < n):
        raise ValueError(f"start must be in [0, {n - 1}], got {start}")

    rows = instance.dist_matrix.tolist()
    cb_interval = 1 if n <= 10 else 25
    inf = math.inf

    started_trace = _begin_trace()
    t0 = time.perf_counter()
    nodes_expanded = 0
    max_frontier = 1
    timed_out = False
    tour: list[int] = []
    length = inf
    heap: list[tuple[int, float, int, int, int]] = []

    try:
        # Depth-first progress priority with greedy edge heuristic prevents backtracking blowup on complete graphs.
        heap = [(-1, 0.0, 0, start, -1)]
        state_nodes: list[int] = []
        state_parents: list[int] = []
        state_masks: list[int] = []
        tie = 0

        while heap:
            if (nodes_expanded & 63) == 0:
                if (stop_check is not None and stop_check()) or (
                    time.perf_counter() - t0 >= time_limit_s
                ):
                    timed_out = True
                    break

            neg_depth, _, _, u, pid = heapq.heappop(heap)
            depth = -neg_depth
            mask = (1 << u) if pid < 0 else (state_masks[pid] | (1 << u))

            cur_id = len(state_nodes)
            state_nodes.append(u)
            state_parents.append(pid)
            state_masks.append(mask)
            nodes_expanded += 1

            if step_callback is not None and nodes_expanded % cb_interval == 0:
                partial = _reconstruct_greedy(cur_id, state_nodes, state_parents)
                step_callback(nodes_expanded, len(heap), partial, inf)

            if depth == n:
                tour = _reconstruct_greedy(cur_id, state_nodes, state_parents)
                length = float(tour_length(tour, instance.dist_matrix))
                break

            row_u = rows[u]
            next_neg_depth = -(depth + 1)
            for v in range(n):
                if not (mask & (1 << v)):
                    tie += 1
                    heapq.heappush(heap, (next_neg_depth, row_u[v], tie, v, cur_id))

            if len(heap) > max_frontier:
                max_frontier = len(heap)

        runtime_s = time.perf_counter() - t0
    finally:
        peak_memory_kb = _end_trace(started_trace)

    if timed_out or not tour:
        tour = []
        length = inf
    gap_pct = None if timed_out else compute_gap(length, instance.optimal_length)

    if step_callback is not None:
        step_callback(nodes_expanded, len(heap), tour, length)

    return RunResult(
        algorithm="greedy",
        dataset=instance.name,
        tour=tour,
        length=length,
        optimal_length=instance.optimal_length,
        gap_pct=gap_pct,
        runtime_s=runtime_s,
        peak_memory_kb=peak_memory_kb,
        nodes_expanded=nodes_expanded,
        max_frontier=max_frontier,
        timed_out=timed_out,
        optimal_proved=False,
    )


def _fast_upper_bound(rows: list[list[float]], start: int, is_sym: bool) -> float:
    n = len(rows)
    vis = [False] * n
    tour = [start]
    vis[start] = True
    cur = start
    for _ in range(n - 1):
        row = rows[cur]
        nxt = min((row[j], j) for j in range(n) if not vis[j])[1]
        vis[nxt] = True
        tour.append(nxt)
        cur = nxt

    if is_sym and n <= 30:
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 1):
                a, b = tour[i - 1], tour[i]
                dab = rows[a][b]
                for j in range(i + 1, n):
                    c, d = tour[j], tour[(j + 1) % n]
                    if rows[a][c] + rows[b][d] + 1e-9 < dab + rows[c][d]:
                        tour[i : j + 1] = reversed(tour[i : j + 1])
                        improved = True
                        break
                if improved:
                    break

    return sum(rows[tour[i]][tour[(i + 1) % n]] for i in range(n))


def run_astar(
    instance: TSPInstance,
    start: int = 0,
    time_limit_s: float = 300.0,
    step_callback: StepCallback | None = None,
    stop_check: StopCheck | None = None,
) -> RunResult:
    n = instance.n
    if n < 2:
        return _trivial_result("astar", instance, start, step_callback)
    if not (0 <= start < n):
        raise ValueError(f"start must be in [0, {n - 1}], got {start}")

    rows = instance.dist_matrix.tolist()
    full_mask = (1 << n) - 1
    shift = max(1, n.bit_length())
    node_mask = (1 << shift) - 1
    cb_interval = 1 if n <= 10 else 25
    inf = math.inf

    is_sym = bool(instance.dist_matrix.shape == (n, n) and (instance.dist_matrix == instance.dist_matrix.T).all())
    sorted_nbrs = [
        sorted((rows[i][j], 1 << j) for j in range(n) if j != i)
        for i in range(n)
    ]
    # Rooting at the vertex with the largest 2-edge lower bound tightens the MST heuristic; rotate tour back to start.
    root = (
        max(range(n), key=lambda i: sorted_nbrs[i][0][0] + sorted_nbrs[i][1][0])
        if n >= 3
        else start
    )
    root_bit = 1 << root
    to_root_nbrs = sorted((rows[j][root], 1 << j) for j in range(n) if j != root)
    bit_to_node = {1 << i: i for i in range(n)}
    # For symmetric TSP (n >= 3), reversing a cycle swaps any pair (a, b); enforcing a before b halves the search tree.
    bit_a = sorted_nbrs[root][-1][1] if (is_sym and n >= 3) else 0
    bit_b = sorted_nbrs[root][0][1] if (is_sym and n >= 3) else 0

    started_trace = _begin_trace()
    t0 = time.perf_counter()
    nodes_expanded = 0
    max_frontier = 1
    timed_out = False
    tour: list[int] = []
    length = inf
    best_complete = inf
    heap: list[tuple[float, float, int]] = []

    try:
        if (stop_check is not None and stop_check()) or time_limit_s <= 0.0:
            timed_out = True
        else:
            # Feasible tour upper bound prunes strictly suboptimal branches (f > ub) without affecting optimality.
            ub = _fast_upper_bound(rows, root, is_sym)
            ub_eps = ub + 1e-9

            # Cache MST(rem) + min_{u in rem} dist(u, root) per unvisited bitmask.
            rem_cache: dict[int, float] = {}
            rem_get = rem_cache.get

            def _rem_bound(rem_mask: int) -> float:
                nodes: list[int] = []
                m = rem_mask
                while m:
                    bt = m & -m
                    nodes.append(bit_to_node[bt])
                    m ^= bt
                mst = _prim_rows(nodes, rows)
                to_root = 0.0
                for d, bt in to_root_nbrs:
                    if rem_mask & bt:
                        to_root = d
                        break
                val = mst + to_root
                rem_cache[rem_mask] = val
                return val

            root_state = (root_bit << shift) | root
            best_g: dict[int, float] = {root_state: 0.0}
            best_get = best_g.get
            parent: dict[int, int] = {}

            init_unvisited = full_mask ^ root_bit
            init_h = _rem_bound(init_unvisited) + sorted_nbrs[root][0][0]
            # Store -g for IEEE-754 exact g recovery and deeper-state tie-breaking on equal f.
            heap = [(init_h, 0.0, root_state)]
            heappop = heapq.heappop
            heappush = heapq.heappush

            while heap:
                if (nodes_expanded & 63) == 0:
                    if (stop_check is not None and stop_check()) or (
                        time.perf_counter() - t0 >= time_limit_s
                    ):
                        timed_out = True
                        break

                _, neg_g, state = heappop(heap)
                if state < 0:
                    last_u = -state - 1
                    raw_tour = _reconstruct_path(last_u, full_mask, root_bit, parent, shift)
                    if root != start:
                        idx = raw_tour.index(start)
                        tour = raw_tour[idx:] + raw_tour[:idx]
                    else:
                        tour = raw_tour
                    length = float(tour_length(tour, instance.dist_matrix))
                    break

                g = -neg_g
                if g > best_g[state]:
                    continue

                nodes_expanded += 1
                u = state & node_mask
                mask = state >> shift

                if step_callback is not None and nodes_expanded % cb_interval == 0:
                    partial = _reconstruct_path(u, mask, root_bit, parent, shift)
                    step_callback(nodes_expanded, len(heap), partial, best_complete)

                if mask == full_mask:
                    total_g = g + rows[u][root]
                    if total_g < best_complete:
                        best_complete = total_g
                    if total_g <= ub_eps:
                        if total_g < ub:
                            ub = total_g
                            ub_eps = total_g + 1e-9
                        heappush(heap, (total_g, -total_g, -(u + 1)))
                else:
                    row_u = rows[u]
                    unvisited_mask = full_mask ^ mask
                    m = (
                        unvisited_mask ^ bit_b
                        if bit_a and (unvisited_mask & bit_a) and (unvisited_mask & bit_b)
                        else unvisited_mask
                    )
                    while m:
                        bit = m & -m
                        m ^= bit
                        v = bit_to_node[bit]
                        next_g = g + row_u[v]
                        if next_g > ub_eps:
                            continue
                        next_state = ((mask | bit) << shift) | v
                        if next_g >= best_get(next_state, inf):
                            continue

                        rem_mask = unvisited_mask ^ bit
                        if rem_mask == 0:
                            h = rows[v][root]
                        elif (rem_mask & (rem_mask - 1)) == 0:
                            w = bit_to_node[rem_mask]
                            h = rows[v][w] + rows[w][root]
                        else:
                            rb = rem_get(rem_mask)
                            if rb is None:
                                rb = _rem_bound(rem_mask)
                            to_rem = 0.0
                            for d, b in sorted_nbrs[v]:
                                if rem_mask & b:
                                    to_rem = d
                                    break
                            h = rb + to_rem

                        f = next_g + h
                        if f > ub_eps:
                            continue
                        best_g[next_state] = next_g
                        parent[next_state] = u
                        heappush(heap, (f, -next_g, next_state))

                if len(heap) > max_frontier:
                    max_frontier = len(heap)

        runtime_s = time.perf_counter() - t0
    finally:
        peak_memory_kb = _end_trace(started_trace)

    optimal_proved = (not timed_out) and bool(tour)
    if not optimal_proved:
        tour = []
        length = inf
    gap_pct = None if timed_out else compute_gap(length, instance.optimal_length)

    if step_callback is not None:
        step_callback(nodes_expanded, len(heap), tour, length)

    return RunResult(
        algorithm="astar",
        dataset=instance.name,
        tour=tour,
        length=length,
        optimal_length=instance.optimal_length,
        gap_pct=gap_pct,
        runtime_s=runtime_s,
        peak_memory_kb=peak_memory_kb,
        nodes_expanded=nodes_expanded,
        max_frontier=max_frontier,
        timed_out=timed_out,
        optimal_proved=optimal_proved,
    )
