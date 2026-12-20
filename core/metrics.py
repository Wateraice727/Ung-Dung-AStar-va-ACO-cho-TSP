from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class RunResult:
    algorithm: str
    dataset: str
    tour: list[int]
    length: float
    optimal_length: float | None
    gap_pct: float | None
    runtime_s: float
    peak_memory_kb: float
    seed: int | None = None
    nodes_expanded: int | None = None
    max_frontier: int | None = None
    iterations: int | None = None
    best_iteration: int | None = None
    timed_out: bool = False
    optimal_proved: bool = False
    convergence: list[float] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def validate_tour(tour: Sequence[int], n: int) -> bool:
    if n <= 0 or len(tour) != n:
        return False
    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in tour):
        return False
    return set(int(v) for v in tour) == set(range(n))


def tour_length(tour: Sequence[int], dist_matrix: np.ndarray) -> float:
    m = len(tour)
    if m == 0:
        return math.inf
    idx = np.asarray(tour, dtype=np.intp)
    return float(dist_matrix[idx, np.roll(idx, -1)].sum())


def compute_gap(length: float, optimal_length: float | None) -> float | None:
    if optimal_length is None or optimal_length <= 0 or not math.isfinite(length):
        return None
    return float((length - optimal_length) / optimal_length * 100.0)


def nearest_neighbor_tour(dist_matrix: np.ndarray, start: int = 0) -> tuple[list[int], float]:
    n = int(dist_matrix.shape[0])
    if n == 0:
        return [], math.inf
    visited = np.zeros(n, dtype=bool)
    cur = int(start)
    visited[cur] = True
    tour = [cur]
    for _ in range(n - 1):
        nxt = int(np.argmin(np.where(visited, np.inf, dist_matrix[cur])))
        visited[nxt] = True
        tour.append(nxt)
        cur = nxt
    return tour, tour_length(tour, dist_matrix)
