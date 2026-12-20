import itertools
import math
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.heuristics import mst_cost, tsp_mst_heuristic
from algorithms.search import run_astar, run_greedy_bfs, run_ucs
from core.metrics import tour_length, validate_tour
from core.tsp import from_coords, load_dataset, solve_exact_dp

SEARCH_RUNNERS = [run_ucs, run_greedy_bfs, run_astar]


def _remaining_best(dist, current, unvisited, start):
    return min(
        dist[current, path[0]]
        + sum(dist[path[i], path[i + 1]] for i in range(len(path) - 1))
        + dist[path[-1], start]
        for path in itertools.permutations(unvisited)
    )


def test_mst_cost_known_graphs():
    square = from_coords("square", [(0, 0), (10, 0), (10, 10), (0, 10)])
    line = from_coords("line", [(0, 0), (1, 0), (3, 0), (6, 0)])
    assert mst_cost([], square.dist_matrix) == 0.0
    assert mst_cost([0], square.dist_matrix) == 0.0
    assert mst_cost([0, 1], square.dist_matrix) == 10.0
    assert mst_cost([0, 1, 2], square.dist_matrix) == 20.0
    assert mst_cost([0, 1, 2, 3], square.dist_matrix) == 30.0
    assert mst_cost([0, 1, 2, 3], line.dist_matrix) == 6.0


@pytest.mark.parametrize("name", ["synthetic_5", "synthetic_6", "synthetic_7", "synthetic_8"])
def test_mst_heuristic_admissible(name):
    inst = load_dataset(name)
    dist = inst.dist_matrix
    states = [
        (0, list(range(1, inst.n)), 0),
        (1, [2, 3, 4], 0),
        (0, [1, 2, 3], 0),
    ]
    for current, unvisited, start in states:
        h = tsp_mst_heuristic(current, unvisited, start, dist)
        assert h <= _remaining_best(dist, current, unvisited, start) + 1e-9


@pytest.mark.parametrize("name", ["synthetic_5", "synthetic_6", "synthetic_7", "synthetic_8"])
def test_mst_heuristic_consistent(name):
    inst = load_dataset(name)
    dist = inst.dist_matrix
    n = inst.n
    for r in range(n):
        for visited_rest in itertools.combinations(range(1, n), r):
            visited = [0, *visited_rest]
            unvisited = [v for v in range(n) if v not in visited]
            for current in visited:
                h_cur = tsp_mst_heuristic(current, unvisited, 0, dist)
                for nxt in unvisited:
                    rest = [v for v in unvisited if v != nxt]
                    h_next = tsp_mst_heuristic(nxt, rest, 0, dist)
                    assert h_cur <= dist[current, nxt] + h_next + 1e-9


@pytest.mark.parametrize("name", [f"synthetic_{n}" for n in range(5, 11)])
def test_ucs_and_astar_match_exact_dp(name):
    inst = load_dataset(name)
    _, exact_length = solve_exact_dp(inst)
    ucs = run_ucs(inst)
    astar = run_astar(inst)
    for result in (ucs, astar):
        assert result.length == exact_length
        assert result.gap_pct == 0.0
        assert result.optimal_proved
        assert not result.timed_out
        assert validate_tour(result.tour, inst.n)
        assert tour_length(result.tour, inst.dist_matrix) == result.length
    assert astar.nodes_expanded <= ucs.nodes_expanded


@pytest.mark.parametrize(("name", "expected"), [("burma14", 3323.0), ("ulysses16", 6859.0)])
def test_astar_solves_geo_instances(name, expected):
    inst = load_dataset(name)
    result = run_astar(inst)
    assert result.length == expected
    assert result.optimal_proved
    assert result.gap_pct == 0.0
    assert validate_tour(result.tour, inst.n)
    assert tour_length(result.tour, inst.dist_matrix) == result.length


def test_greedy_bfs_kroa100_fast_and_valid():
    inst = load_dataset("kroA100")
    t0 = time.perf_counter()
    result = run_greedy_bfs(inst)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert result.runtime_s < 2.0
    assert not result.timed_out
    assert validate_tour(result.tour, 100)
    assert tour_length(result.tour, inst.dist_matrix) == result.length


@pytest.mark.parametrize("runner", SEARCH_RUNNERS, ids=lambda fn: fn.__name__)
def test_search_stop_check_and_time_limit(runner):
    inst = load_dataset("synthetic_8")

    stopped = runner(inst, stop_check=lambda: True)
    assert stopped.timed_out
    assert not stopped.optimal_proved
    assert stopped.tour == []
    assert math.isinf(stopped.length)

    limited = runner(inst, time_limit_s=0.0)
    assert limited.timed_out
    assert not limited.optimal_proved
    assert limited.tour == []
    assert math.isinf(limited.length)


@pytest.mark.parametrize("runner", SEARCH_RUNNERS, ids=lambda fn: fn.__name__)
def test_search_step_callback(runner):
    inst = load_dataset("synthetic_8")
    calls = []
    result = runner(inst, step_callback=lambda *args: calls.append(args))
    assert calls
    assert calls[-1][2] == result.tour
    assert calls[-1][3] == result.length
    assert validate_tour(result.tour, inst.n)
