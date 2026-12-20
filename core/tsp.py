from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class TSPInstance:
    name: str
    coords: np.ndarray
    dist_matrix: np.ndarray
    edge_weight_type: str
    optimal_length: float | None = None
    comment: str = ""

    @property
    def n(self) -> int:
        return int(self.coords.shape[0])


def compute_distance_matrix(coords: np.ndarray, edge_weight_type: str = "EUC_2D") -> np.ndarray:
    pts = np.asarray(coords, dtype=np.float64)
    n = int(pts.shape[0])
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)
    ewt = edge_weight_type.strip().upper()
    if ewt == "EUC_2D":
        dx = pts[:, 0:1] - pts[:, 0:1].T
        dy = pts[:, 1:2] - pts[:, 1:2].T
        mat = np.floor(np.hypot(dx, dy) + 0.5)
        np.fill_diagonal(mat, 0.0)
        return mat.astype(np.float64, copy=False)
    if ewt == "GEO":
        # Reinelt TSPLIB GEO converts DD.MM (truncated toward zero) using PI=3.141592, RRR=6378.388.
        deg = np.trunc(pts)
        rad = 3.141592 * (deg + 5.0 * (pts - deg) / 3.0) / 180.0
        lat, lon = rad[:, 0:1], rad[:, 1:2]
        q1 = np.cos(lon - lon.T)
        q2 = np.cos(lat - lat.T)
        q3 = np.cos(lat + lat.T)
        arg = np.clip(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3), -1.0, 1.0)
        mat = np.triu(np.floor(6378.388 * np.arccos(arg) + 1.0), 1)
        return (mat + mat.T).astype(np.float64, copy=False)
    raise ValueError(f"Unsupported edge_weight_type: {edge_weight_type}")


def load_tsplib(path: str | Path, optimal_length: float | None = None) -> TSPInstance:
    p = Path(path)
    name = p.stem
    comment = ""
    ewt = "EUC_2D"
    dim: int | None = None
    coords_list: list[tuple[float, float]] = []
    in_coords = False
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        upper = line.upper()
        if upper == "EOF":
            break
        if upper == "NODE_COORD_SECTION":
            in_coords = True
            continue
        if in_coords:
            if ":" in line or upper.endswith("_SECTION"):
                break
            parts = line.split()
            coords_list.append((float(parts[1]), float(parts[2])))
        elif ":" in line:
            k, _, v = line.partition(":")
            key, val = k.strip().upper(), v.strip()
            if key == "NAME" and val:
                name = val[:-4] if val.lower().endswith(".tsp") else val
            elif key == "COMMENT" and val:
                comment = f"{comment} {val}".strip() if comment else val
            elif key == "DIMENSION" and val:
                dim = int(val)
            elif key == "EDGE_WEIGHT_TYPE" and val:
                ewt = val.upper()
    if dim is not None and len(coords_list) != dim:
        raise ValueError(f"{p.name}: expected {dim} coordinates, got {len(coords_list)}")
    coords = np.asarray(coords_list, dtype=np.float64)
    opt = float(optimal_length) if optimal_length is not None else None
    return TSPInstance(
        name=name,
        coords=coords,
        dist_matrix=compute_distance_matrix(coords, ewt),
        edge_weight_type=ewt,
        optimal_length=opt,
        comment=comment,
    )


def _resolve_root(datasets_root: str | Path | None) -> Path:
    return Path(datasets_root) if datasets_root is not None else Path(__file__).resolve().parent.parent / "datasets"


def load_dataset(name: str, datasets_root: str | Path | None = None) -> TSPInstance:
    root = _resolve_root(datasets_root)
    key = name[:-4] if name.lower().endswith(".tsp") else name
    for group in ("tsplib", "synthetic"):
        gdir = root / group
        meta_path = gdir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if key in meta:
                entry = meta[key]
                return load_tsplib(gdir / entry.get("file", f"{key}.tsp"), optimal_length=entry.get("optimal_length"))
        candidate = gdir / f"{key}.tsp"
        if candidate.is_file():
            return load_tsplib(candidate)
    raise FileNotFoundError(f"Dataset not found: {name}")


def list_datasets(datasets_root: str | Path | None = None) -> list[dict]:
    root = _resolve_root(datasets_root)
    items: list[dict] = []
    for group in ("synthetic", "tsplib"):
        gdir = root / group
        if not gdir.is_dir():
            continue
        meta_path = gdir / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        seen_files: set[str] = set()
        for name, info in meta.items():
            fname = info.get("file", f"{name}.tsp")
            seen_files.add(fname)
            opt = info.get("optimal_length")
            items.append({
                "name": name,
                "group": group,
                "n": int(info["n"]),
                "edge_weight_type": str(info["edge_weight_type"]),
                "optimal_length": float(opt) if opt is not None else None,
                "path": str((gdir / fname).resolve()),
            })
        for p in sorted(gdir.glob("*.tsp")):
            if p.name not in seen_files:
                inst = load_tsplib(p)
                items.append({
                    "name": inst.name,
                    "group": group,
                    "n": inst.n,
                    "edge_weight_type": inst.edge_weight_type,
                    "optimal_length": inst.optimal_length,
                    "path": str(p.resolve()),
                })
    items.sort(key=lambda d: (0 if d["group"] == "synthetic" else 1, d["n"], d["name"]))
    return items


def from_coords(
    name: str,
    coords: Sequence[tuple[float, float]],
    edge_weight_type: str = "EUC_2D",
    optimal_length: float | None = None,
) -> TSPInstance:
    arr = np.empty((0, 2), dtype=np.float64) if len(coords) == 0 else np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("coords must have shape (n, 2)")
    ewt = edge_weight_type.strip().upper()
    opt = float(optimal_length) if optimal_length is not None else None
    return TSPInstance(
        name=name,
        coords=arr,
        dist_matrix=compute_distance_matrix(arr, ewt),
        edge_weight_type=ewt,
        optimal_length=opt,
    )


def generate_synthetic(n: int, seed: int = 42, scale: float = 100.0) -> TSPInstance:
    if n < 0:
        raise ValueError("n must be non-negative")
    rng = np.random.default_rng(seed)
    coords = np.round(rng.uniform(0.0, scale, size=(n, 2)), 4)
    return TSPInstance(
        name=f"synthetic_{n}",
        coords=coords,
        dist_matrix=compute_distance_matrix(coords, "EUC_2D"),
        edge_weight_type="EUC_2D",
    )


def solve_exact_dp(instance: TSPInstance) -> tuple[list[int], float]:
    n = instance.n
    if n == 0:
        return [], math.inf
    if n > 18:
        raise ValueError(f"solve_exact_dp supports n <= 18, got {n}")
    dist = instance.dist_matrix
    if n == 1:
        return [0], 0.0
    # Fix city 0 as tour start; index remaining cities 1..n-1 as bits 0..m-1.
    m = n - 1
    size_total = 1 << m
    dp = np.full((size_total, m), np.inf, dtype=np.float64)
    parent = np.full((size_total, m), -1, dtype=np.int8)
    for j in range(m):
        dp[1 << j, j] = dist[0, j + 1]

    masks_all = np.arange(size_total, dtype=np.int32)
    pop = np.zeros(size_total, dtype=np.int8)
    for b in range(m):
        pop += ((masks_all >> b) & 1).astype(np.int8)

    sub_dist = dist[1:, 1:]
    for s in range(2, m + 1):
        layer = masks_all[pop == s]
        for j in range(m):
            bit = 1 << j
            sub = layer[(layer & bit) != 0]
            cand = dp[sub ^ bit] + sub_dist[:, j]
            best_prev = np.argmin(cand, axis=1)
            dp[sub, j] = cand[np.arange(sub.shape[0]), best_prev]
            parent[sub, j] = best_prev

    full = size_total - 1
    final_cand = dp[full] + dist[1:, 0]
    cur = int(np.argmin(final_cand))
    best_length = float(final_cand[cur])

    rev: list[int] = []
    mask = full
    while cur != -1:
        rev.append(cur + 1)
        prev_cur = int(parent[mask, cur])
        mask ^= 1 << cur
        cur = prev_cur
    return [0] + rev[::-1], best_length
