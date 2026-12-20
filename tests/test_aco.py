import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.aco import run_ant_colony_system, run_ant_system, run_max_min_ant_system
from core.metrics import tour_length, validate_tour
from core.tsp import load_dataset

RUNNERS = [run_ant_system, run_ant_colony_system, run_max_min_ant_system]


@pytest.mark.parametrize("runner", RUNNERS, ids=lambda fn: fn.__name__)
def test_seed_determinism_and_valid_tour(runner):
    inst = load_dataset("synthetic_8")
    seen = []
    first = runner(inst, iterations=25, seed=11, step_callback=lambda *a: seen.append(a))
    second = runner(inst, iterations=25, seed=11)

    assert first.length == second.length
    assert first.tour == second.tour
    assert first.convergence == second.convergence

    assert validate_tour(first.tour, inst.n)
    assert first.tour[0] == 0
    assert tour_length(first.tour, inst.dist_matrix) == first.length
    assert len(first.convergence) == 25
    assert all(
        first.convergence[i] >= first.convergence[i + 1]
        for i in range(len(first.convergence) - 1)
    )

    assert len(seen) == 25
    _, _, _, tau, tau_min, tau_max = seen[-1]
    off_diag = tau[~np.eye(inst.n, dtype=bool)]
    assert tau_min > 0.0
    assert tau_min <= tau_max
    assert np.all(np.diag(tau) == 0.0)
    assert off_diag.min() >= tau_min - 1e-12
    assert off_diag.max() <= tau_max + 1e-12


def test_mmas_pheromone_bounds_and_extra():
    inst = load_dataset("synthetic_10")
    seen = []
    result = run_max_min_ant_system(
        inst, iterations=15, seed=2, step_callback=lambda *a: seen.append(a),
    )
    assert "tau_min" in result.extra
    assert "tau_max" in result.extra

    tau, tau_min, tau_max = seen[-1][3], seen[-1][4], seen[-1][5]
    assert result.extra["tau_min"] == pytest.approx(tau_min)
    assert result.extra["tau_max"] == pytest.approx(tau_max)
    assert tau_min > 0.0
    assert tau_min <= tau_max

    mask = ~np.eye(inst.n, dtype=bool)
    off_diag = tau[mask]
    assert off_diag.min() >= tau_min
    assert off_diag.max() <= tau_max
    assert np.all(np.diag(tau) == 0.0)
    assert np.allclose(tau, tau.T)


@pytest.mark.parametrize("runner", RUNNERS, ids=lambda fn: fn.__name__)
def test_stop_check_stops_early_cleanly(runner):
    inst = load_dataset("synthetic_8")
    checks = []

    def stop_after_three():
        checks.append(1)
        return len(checks) > 3

    result = runner(inst, iterations=100, seed=0, stop_check=stop_after_three)
    assert result.iterations == 3
    assert len(result.convergence) == 3
    assert validate_tour(result.tour, inst.n)
    assert tour_length(result.tour, inst.dist_matrix) == result.length

    immediate = runner(inst, iterations=50, seed=0, stop_check=lambda: True)
    assert immediate.iterations == 0
    assert immediate.convergence == []
    assert validate_tour(immediate.tour, inst.n)
    assert tour_length(immediate.tour, inst.dist_matrix) == immediate.length


def test_aco_source_has_no_local_search():
    source = (Path(__file__).resolve().parent.parent / "algorithms" / "aco.py").read_text(
        encoding="utf-8",
    )
    assert re.search(r"2-opt|two_opt|3-opt|local_search", source) is None
