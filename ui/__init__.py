import importlib
import math

# key: (module, function, short label, full label)
ALGORITHMS = {
    "ucs": ("algorithms.search", "run_ucs", "UCS", "UCS"),
    "greedy": ("algorithms.search", "run_greedy_bfs", "Greedy BFS", "Greedy BFS"),
    "astar": ("algorithms.search", "run_astar", "A*", "A*"),
    "as": ("algorithms.aco", "run_ant_system", "AS", "Ant System (AS)"),
    "acs": ("algorithms.aco", "run_ant_colony_system", "ACS", "Ant Colony System (ACS)"),
    "mmas": ("algorithms.aco", "run_max_min_ant_system", "MMAS", "Min-Max Ant System (MMAS)"),
}


def load_runner(key):
    module, name = ALGORITHMS[key][:2]
    return getattr(importlib.import_module(module), name)


def is_aco(key):
    return ALGORITHMS[key][0] == "algorithms.aco"


def fmt(value, decimals=1):
    if value is None or not math.isfinite(value):
        return "–"
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")
