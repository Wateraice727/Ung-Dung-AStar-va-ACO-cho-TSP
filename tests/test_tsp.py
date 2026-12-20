import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.metrics import compute_gap, nearest_neighbor_tour, tour_length, validate_tour
from core.tsp import (
    compute_distance_matrix,
    from_coords,
    generate_synthetic,
    list_datasets,
    load_dataset,
    solve_exact_dp,
)


def _geo_scalar(a, b):
    def rad(v):
        deg = math.trunc(v)
        return 3.141592 * (deg + 5.0 * (v - deg) / 3.0) / 180.0

    la1, lo1, la2, lo2 = rad(a[0]), rad(a[1]), rad(b[0]), rad(b[1])
    q1 = math.cos(lo1 - lo2)
    q2 = math.cos(la1 - la2)
    q3 = math.cos(la1 + la2)
    arg = max(-1.0, min(1.0, 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)))
    return math.floor(6378.388 * math.acos(arg) + 1.0)


def test_euc2d_nint_exact_values():
    coords = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0], [0.0, 1.5], [0.0, 2.5]])
    dist = compute_distance_matrix(coords, "EUC_2D")
    expected = np.array([
        [0, 5, 1, 2, 3],
        [5, 0, 4, 4, 3],
        [1, 4, 0, 1, 2],
        [2, 4, 1, 0, 1],
        [3, 3, 2, 1, 0],
    ], dtype=np.float64)
    np.testing.assert_array_equal(dist, expected)
    assert np.array_equal(dist, dist.T)
    assert np.all(np.diag(dist) == 0.0)


def test_geo_matches_reinelt_scalar_formula():
    inst = load_dataset("burma14")
    assert inst.edge_weight_type == "GEO"
    for i in range(inst.n):
        for j in range(i + 1, inst.n):
            assert inst.dist_matrix[i, j] == _geo_scalar(inst.coords[i], inst.coords[j])
    assert inst.dist_matrix[0, 1] == 153.0
    assert np.array_equal(inst.dist_matrix, inst.dist_matrix.T)
    assert np.all(np.diag(inst.dist_matrix) == 0.0)


@pytest.mark.parametrize(("name", "expected"), [("burma14", 3323.0), ("ulysses16", 6859.0)])
def test_exact_dp_known_optima(name, expected):
    inst = load_dataset(name)
    tour, length = solve_exact_dp(inst)
    assert length == expected
    assert inst.optimal_length == expected
    assert tour[0] == 0
    assert validate_tour(tour, inst.n)
    assert tour_length(tour, inst.dist_matrix) == length


def test_exact_dp_small_known_tours():
    square = from_coords("square", [(0, 0), (10, 0), (10, 10), (0, 10)])
    tour, length = solve_exact_dp(square)
    assert length == 40.0
    assert validate_tour(tour, square.n)

    triangle = from_coords("triangle", [(0, 0), (3, 0), (0, 4)])
    tour, length = solve_exact_dp(triangle)
    assert length == 12.0
    assert validate_tour(tour, triangle.n)


def test_all_datasets_list_and_load():
    entries = list_datasets()
    assert len(entries) == 13
    expected_names = {f"synthetic_{n}" for n in range(5, 13)} | {
        "burma14", "ulysses16", "eil51", "berlin52", "kroA100",
    }
    assert {d["name"] for d in entries} == expected_names

    by_name = {d["name"]: d for d in entries}
    assert (by_name["eil51"]["n"], by_name["eil51"]["optimal_length"]) == (51, 426.0)
    assert (by_name["berlin52"]["n"], by_name["berlin52"]["optimal_length"]) == (52, 7542.0)
    assert (by_name["kroA100"]["n"], by_name["kroA100"]["optimal_length"]) == (100, 21282.0)

    for entry in entries:
        inst = load_dataset(entry["name"])
        assert inst.n == entry["n"]
        assert inst.edge_weight_type == entry["edge_weight_type"]
        assert inst.optimal_length == entry["optimal_length"]
        assert inst.coords.shape == (inst.n, 2)
        assert inst.dist_matrix.shape == (inst.n, inst.n)
        assert np.array_equal(inst.dist_matrix, inst.dist_matrix.T)
        assert np.all(np.diag(inst.dist_matrix) == 0.0)

    assert load_dataset("burma14.tsp").name == "burma14"


def test_validate_tour_length_and_gap():
    square = from_coords("square", [(0, 0), (10, 0), (10, 10), (0, 10)])
    assert validate_tour([0, 1, 2, 3], 4)
    assert validate_tour([3, 2, 1, 0], 4)
    assert not validate_tour([0, 0, 1, 2], 4)
    assert not validate_tour([0, 1, 2], 4)
    assert not validate_tour([0, 1, 2, 4], 4)
    assert not validate_tour([0, True], 2)
    assert not validate_tour([], 0)

    assert tour_length([0, 1, 2, 3], square.dist_matrix) == 40.0
    assert tour_length([0, 3, 2, 1], square.dist_matrix) == 40.0
    assert math.isinf(tour_length([], square.dist_matrix))
    assert tour_length([0], np.array([[0.0]])) == 0.0

    assert compute_gap(110.0, 100.0) == pytest.approx(10.0)
    assert compute_gap(100.0, 100.0) == 0.0
    assert compute_gap(100.0, None) is None
    assert compute_gap(math.inf, 100.0) is None
    assert compute_gap(100.0, 0.0) is None


def test_nearest_neighbor_tour():
    square = from_coords("square", [(0, 0), (10, 0), (10, 10), (0, 10)])
    for start in (0, 2):
        tour, length = nearest_neighbor_tour(square.dist_matrix, start=start)
        assert tour[0] == start
        assert validate_tour(tour, square.n)
        assert length == tour_length(tour, square.dist_matrix)

    assert nearest_neighbor_tour(np.empty((0, 0))) == ([], math.inf)
    assert nearest_neighbor_tour(np.array([[0.0]])) == ([0], 0.0)


def test_from_coords_and_synthetic_edges():
    empty = from_coords("empty", [])
    assert empty.n == 0
    assert empty.coords.shape == (0, 2)
    assert empty.dist_matrix.shape == (0, 0)
    tour, length = solve_exact_dp(empty)
    assert tour == [] and math.isinf(length)

    single = from_coords("single", [(5.0, 5.0)])
    assert single.n == 1
    assert single.dist_matrix.tolist() == [[0.0]]
    assert solve_exact_dp(single) == ([0], 0.0)
    assert validate_tour([0], 1)

    with pytest.raises(ValueError):
        from_coords("bad", [(1.0, 2.0, 3.0)])
    with pytest.raises(ValueError):
        from_coords("bad", [(0.0, 0.0)], edge_weight_type="MANHATTAN")

    assert generate_synthetic(0).n == 0
    assert solve_exact_dp(generate_synthetic(1, seed=3)) == ([0], 0.0)

    a = generate_synthetic(6, seed=42)
    b = generate_synthetic(6, seed=42)
    np.testing.assert_array_equal(a.coords, b.coords)
    np.testing.assert_array_equal(a.dist_matrix, b.dist_matrix)
    assert not np.array_equal(a.coords, generate_synthetic(6, seed=7).coords)

    with pytest.raises(ValueError):
        generate_synthetic(-1)
    with pytest.raises(ValueError):
        solve_exact_dp(load_dataset("eil51"))
