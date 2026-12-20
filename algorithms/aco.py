from __future__ import annotations

import time
import tracemalloc

import numpy as np

from core.metrics import RunResult, compute_gap, nearest_neighbor_tour, tour_length
from core.tsp import TSPInstance


def _eta_beta(dist: np.ndarray, beta: float) -> np.ndarray:
    eta = (1.0 / np.where(dist > 0.0, dist, np.inf)) ** beta
    np.fill_diagonal(eta, 0.0)
    return eta


def _construct(src, starts, rng, acs=None) -> np.ndarray:
    # src holds AS/MMAS weights, or the live ACS tau whose rows are weighted per step
    n, m = len(src), len(starts)
    # step-major layout lets argmax write straight into the next tour row
    tt = np.empty((n + 1, m), dtype=np.intp)
    tt[0] = tt[n] = starts
    avail = np.ones((m, n))
    flat = avail.reshape(-1)
    off = np.arange(m) * n
    flat[off + starts] = 0.0
    buf = np.empty((m, n))
    buf2 = np.empty((m, n))
    hit = np.empty((m, n), dtype=bool)
    tgt = np.empty(m)
    idx = np.empty(m, dtype=np.intp)
    last, tgt_col = buf[:, -1], tgt[:, None]
    r = rng.random((n, m))
    if acs:
        eta, alpha, q0, xi, tau_0 = acs
        greedy_mask = rng.random((n, m)) <= q0
    for step in range(1, n):
        cur, nxt = tt[step - 1], tt[step]
        np.take(src, cur, axis=0, out=buf)
        if acs:
            np.power(buf, alpha, out=buf)
            buf *= np.take(eta, cur, axis=0, out=buf2)
            buf += 1e-300
        buf *= avail
        if acs:
            greedy = buf.argmax(axis=1)
        # visited weights are 0, so the first cumsum crossing is always unvisited
        np.cumsum(buf, axis=1, out=buf)
        np.multiply(r[step], last, out=tgt)
        np.greater(buf, tgt_col, out=hit)
        hit.argmax(axis=1, out=nxt)
        if acs:
            np.copyto(nxt, greedy, where=greedy_mask[step])
            src[cur, nxt] = src[nxt, cur] = (1.0 - xi) * src[cur, nxt] + xi * tau_0
        np.add(off, nxt, out=idx)
        flat[idx] = 0.0
    if acs:
        cur, nxt = tt[n - 1], tt[n]
        src[cur, nxt] = src[nxt, cur] = (1.0 - xi) * src[cur, nxt] + xi * tau_0
    return tt[:n].T


def _lengths(tours: np.ndarray, dist: np.ndarray) -> np.ndarray:
    return dist[tours, np.roll(tours, -1, axis=1)].sum(axis=1)


def _canonical(tour: np.ndarray) -> list[int]:
    return np.roll(tour, -int(np.argmax(tour == 0))).tolist()


def _deposit(tau: np.ndarray, tours: np.ndarray, amounts: np.ndarray) -> None:
    u = tours
    v = np.roll(tours, -1, axis=1)
    amt = np.broadcast_to(amounts[:, None], u.shape)
    np.add.at(tau, (u, v), amt)
    np.add.at(tau, (v, u), amt)


def _mmas_bounds(length: float, rho: float, p_best: float, n: int) -> tuple[float, float]:
    tau_max = 1.0 / (rho * length)
    root_p = p_best ** (1.0 / max(n, 2))
    denom = max(1e-9, (n / 2.0 - 1.0) * root_p)
    tau_min = min(tau_max, max(1e-12, tau_max * (1.0 - root_p) / denom))
    return tau_min, tau_max


def _solve(algo, instance, m, alpha, beta, rho, params, iterations, seed, step_callback, stop_check):
    tracing = not tracemalloc.is_tracing()
    if tracing:
        tracemalloc.start()
    peak_kb = None
    t0 = time.perf_counter()
    try:
        dist = instance.dist_matrix
        n = instance.n
        rng = np.random.default_rng(seed)
        eta = _eta_beta(dist, beta)
        _, l_nn = nearest_neighbor_tour(dist, start=0)
        if not l_nn > 0:
            l_nn = 1.0
        tau_min, tau_max = 0.0, 0.0
        if algo == "as":
            tau_0 = m / l_nn
        elif algo == "acs":
            tau_0 = 1.0 / (n * l_nn)
        else:
            tau_min, tau_max = _mmas_bounds(l_nn, rho, params["p_best"], n)
            tau_0 = tau_max
        tau = np.full((n, n), tau_0, dtype=np.float64)
        np.fill_diagonal(tau, 0.0)
        acs = (eta, alpha, params["q0"], params["xi"], tau_0) if algo == "acs" else None
        l_gb = l_nn

        best_len = np.inf
        best_tour: list[int] = [0]
        best_arr = np.arange(n)
        best_it = 0
        conv: list[float] = []
        done = 0
        for it in range(1, iterations + 1):
            if stop_check is not None and stop_check():
                break
            starts = rng.integers(0, n, size=m)
            if acs:
                tours = _construct(tau, starts, rng, acs)
            else:
                # the 1e-300 floor keeps every unvisited city selectable after underflow
                tours = _construct((tau ** alpha) * eta + 1e-300, starts, rng)
            lens = _lengths(tours, dist)
            k = int(np.argmin(lens))
            if lens[k] < best_len:
                best_len = float(lens[k])
                best_arr = tours[k]
                best_tour = _canonical(tours[k])
                best_it = it

            if algo == "as":
                tau *= 1.0 - rho
                _deposit(tau, tours, params["Q"] / lens)
            elif algo == "acs":
                u = best_arr
                v = np.roll(best_arr, -1)
                tau[u, v] = tau[v, u] = (1.0 - rho) * tau[u, v] + rho / best_len
            else:
                if best_len < l_gb:
                    l_gb = best_len
                    tau_min, tau_max = _mmas_bounds(l_gb, rho, params["p_best"], n)
                if it <= 75:
                    period = 25
                elif it <= 150:
                    period = 5
                elif it <= 250:
                    period = 3
                else:
                    period = 2
                tau *= 1.0 - rho
                if it % period == 0:
                    _deposit(tau, best_arr[None, :], np.array([1.0 / best_len]))
                else:
                    _deposit(tau, tours[k][None, :], np.array([1.0 / lens[k]]))
                np.clip(tau, tau_min, tau_max, out=tau)
                np.fill_diagonal(tau, 0.0)

            conv.append(best_len)
            done = it
            if peak_kb is None:
                # later iterations reallocate the same buffers, so iteration 1 holds the peak;
                # tracing the whole loop would triple runtime_s
                peak_kb = tracemalloc.get_traced_memory()[1] / 1024.0
                if tracing:
                    tracemalloc.stop()
                    tracing = False
            if step_callback is not None:
                cb_min, cb_max = (tau_min, tau_max) if algo == "mmas" else (float(tau[tau > 0].min()) if np.any(tau > 0) else 0.0, float(tau.max()))
                step_callback(it, list(best_tour), best_len, tau, cb_min, cb_max)

        runtime = time.perf_counter() - t0
        if peak_kb is None:
            peak_kb = tracemalloc.get_traced_memory()[1] / 1024.0
    finally:
        if tracing:
            tracemalloc.stop()

    if done == 0:
        best_tour, _ = nearest_neighbor_tour(dist, start=0)
        best_len = tour_length(best_tour, dist)
    extra = {"alpha": alpha, "beta": beta, "rho": rho, "n_ants": m, **params}
    if algo == "mmas":
        extra.update(tau_min=tau_min, tau_max=tau_max)
    return RunResult(
        algorithm=algo,
        dataset=instance.name,
        tour=best_tour,
        length=best_len,
        optimal_length=instance.optimal_length,
        gap_pct=compute_gap(best_len, instance.optimal_length),
        runtime_s=runtime,
        peak_memory_kb=peak_kb,
        seed=seed,
        iterations=done,
        best_iteration=best_it if done else None,
        convergence=conv,
        extra=extra,
    )


def run_ant_system(instance: TSPInstance, *, n_ants: int | None = None, alpha: float = 1.0,
                   beta: float = 3.0, rho: float = 0.5, Q: float = 1.0, iterations: int = 500,
                   seed: int = 0, step_callback=None, stop_check=None) -> RunResult:
    m = instance.n if n_ants is None else n_ants
    return _solve("as", instance, m, alpha, beta, rho, {"Q": Q}, iterations, seed,
                  step_callback, stop_check)


def run_ant_colony_system(instance: TSPInstance, *, n_ants: int = 10, alpha: float = 1.0,
                          beta: float = 3.0, rho: float = 0.1, xi: float = 0.1, q0: float = 0.9,
                          iterations: int = 500, seed: int = 0, step_callback=None,
                          stop_check=None) -> RunResult:
    return _solve("acs", instance, n_ants, alpha, beta, rho, {"xi": xi, "q0": q0}, iterations,
                  seed, step_callback, stop_check)


def run_max_min_ant_system(instance: TSPInstance, *, n_ants: int | None = None, alpha: float = 1.0,
                           beta: float = 3.0, rho: float = 0.02, p_best: float = 0.05,
                           iterations: int = 500, seed: int = 0, step_callback=None,
                           stop_check=None) -> RunResult:
    m = instance.n if n_ants is None else n_ants
    return _solve("mmas", instance, m, alpha, beta, rho, {"p_best": p_best}, iterations, seed,
                  step_callback, stop_check)
