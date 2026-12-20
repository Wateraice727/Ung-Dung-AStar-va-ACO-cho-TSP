import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from core.tsp import list_datasets, load_dataset  # noqa: E402
from ui import load_runner  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
SEEDS = range(10)
ACO = ("as", "acs", "mmas")
SYNTHETIC = [f"synthetic_{n}" for n in range(5, 13)]
SMALL = ["burma14", "ulysses16"]
LARGE = ["eil51", "berlin52", "kroA100"]

RAW_FIELDS = ["dataset", "group", "n", "optimal_length", "algorithm", "seed", "length", "gap_pct",
              "runtime_s", "peak_memory_kb", "nodes_expanded", "max_frontier", "iterations",
              "best_iteration", "timed_out", "optimal_proved"]
SUMMARY_FIELDS = ["dataset", "group", "n", "optimal_length", "algorithm", "runs", "best", "mean", "std",
                  "gap_best_pct", "gap_mean_pct", "runtime_mean_s", "peak_mem_kb", "best_iter_mean",
                  "nodes_expanded", "max_frontier", "timed_out_count", "optimal_proved"]


def jobs():
    for name in SYNTHETIC:
        yield from ((name, a, 60.0, None) for a in ("ucs", "greedy", "astar"))
    for name in SMALL:
        yield from ((name, "ucs", 60.0, None), (name, "greedy", 60.0, None), (name, "astar", 120.0, None))
    for name in LARGE:
        yield (name, "greedy", 60.0, None)
    for name in SYNTHETIC + SMALL + LARGE:
        yield from ((name, a, None, s) for a in ACO for s in SEEDS)


def run_one(job):
    name, key, limit, seed = job
    instance = load_dataset(name)
    runner = load_runner(key)
    if seed is None:
        r = runner(instance, time_limit_s=limit)
    else:
        r = runner(instance, seed=seed, iterations=500)
    return job, r


def blank(v):
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else v


def raw_row(meta, key, r):
    return {
        "dataset": r.dataset, "group": meta["group"], "n": meta["n"], "optimal_length": blank(r.optimal_length),
        "algorithm": key, "seed": blank(r.seed), "length": r.length, "gap_pct": blank(r.gap_pct),
        "runtime_s": r.runtime_s, "peak_memory_kb": r.peak_memory_kb,
        "nodes_expanded": blank(r.nodes_expanded), "max_frontier": blank(r.max_frontier),
        "iterations": blank(r.iterations), "best_iteration": blank(r.best_iteration),
        "timed_out": r.timed_out, "optimal_proved": r.optimal_proved,
    }


def summarize(meta, key, results):
    lengths = np.array([r.length for r in results])
    gaps = [r.gap_pct for r in results if r.gap_pct is not None]
    timed_out = sum(r.timed_out for r in results)
    first = results[0]
    row = {
        "dataset": first.dataset, "group": meta["group"], "n": meta["n"],
        "optimal_length": blank(first.optimal_length), "algorithm": key, "runs": len(results),
        "runtime_mean_s": float(np.mean([r.runtime_s for r in results])),
        "peak_mem_kb": float(np.mean([r.peak_memory_kb for r in results])),
        "best_iter_mean": "", "nodes_expanded": "", "max_frontier": "",
        "timed_out_count": timed_out, "optimal_proved": any(r.optimal_proved for r in results),
    }
    if timed_out == len(results):
        row.update(best="TIMEOUT", mean="TIMEOUT", std="TIMEOUT", gap_best_pct="TIMEOUT", gap_mean_pct="TIMEOUT")
    else:
        row.update(best=float(lengths.min()), mean=float(lengths.mean()), std=float(lengths.std(ddof=0)),
                   gap_best_pct=min(gaps) if gaps else "", gap_mean_pct=float(np.mean(gaps)) if gaps else "")
    if key in ACO:
        row["best_iter_mean"] = float(np.mean([r.best_iteration for r in results]))
    else:
        row["nodes_expanded"] = blank(first.nodes_expanded)
        row["max_frontier"] = blank(first.max_frontier)
    return row


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {d["name"]: d for d in list_datasets()}
    order = {name: i for i, name in enumerate(SYNTHETIC + SMALL + LARGE)}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        done = list(pool.map(run_one, jobs(), chunksize=1))
    groups = {}
    for (name, key, _, _seed), r in done:
        groups.setdefault((name, key), []).append(r)

    keys = sorted(groups, key=lambda k: (order[k[0]], ["ucs", "greedy", "astar", *ACO].index(k[1])))
    raw, summary, curves, tours = [], [], {}, {}
    for name, key in keys:
        results = sorted(groups[(name, key)], key=lambda r: r.seed or 0)
        raw.extend(raw_row(meta[name], key, r) for r in results)
        summary.append(summarize(meta[name], key, results))
        coords = load_dataset(name).coords.tolist()
        if key in ACO:
            c = np.array([r.convergence for r in results], dtype=float)
            curves.setdefault(name, {})[key] = {"mean": c.mean(axis=0).tolist(), "std": c.std(axis=0).tolist()}
        done_runs = [r for r in results if not r.timed_out]
        if done_runs:
            best = min(done_runs, key=lambda r: r.length)
            tours.setdefault(name, {})[key] = {
                "length": best.length, "gap_pct": best.gap_pct, "tour": [int(v) for v in best.tour], "coords": coords,
            }

    write_csv(OUT / "benchmark_raw.csv", RAW_FIELDS, raw)
    write_csv(OUT / "benchmark_summary.csv", SUMMARY_FIELDS, summary)
    (OUT / "convergence_curves.json").write_text(json.dumps(curves), encoding="utf-8")
    (OUT / "best_tours.json").write_text(json.dumps(tours), encoding="utf-8")
    print(f"{len(raw)} runs, {len(summary)} groups, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
