import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
FIGS = RESULTS / "figures"

BG, INK, GRID = "#F8FAF9", "#1D2833", "#C3CBD2"
NAVY, OCHRE, SLATE = "#003B6F", "#B5800F", "#5C6F7E"
LABEL = {"ucs": "UCS", "greedy": "Greedy BFS", "astar": "A*", "as": "AS", "acs": "ACS", "mmas": "MMAS"}
COLOR = {"ucs": SLATE, "greedy": OCHRE, "astar": NAVY, "as": SLATE, "acs": OCHRE, "mmas": NAVY}
SYNTHETIC = [f"synthetic_{n}" for n in range(5, 13)]
SMALL = ["burma14", "ulysses16"]
LARGE = ["eil51", "berlin52", "kroA100"]
TSPLIB = SMALL + LARGE

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def read_csv(name):
    with open(RESULTS / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(FIGS / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_nodes(summary):
    rows = {(r["dataset"], r["algorithm"]): r for r in summary}
    names = SYNTHETIC + SMALL
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for key, marker in (("ucs", "o"), ("greedy", "s"), ("astar", "^")):
        xs, ys = [], []
        for name in names:
            r = rows[(name, key)]
            xs.append(int(r["n"]))
            ys.append(int(r["nodes_expanded"]))
        ax.plot(xs, ys, marker=marker, color=COLOR[key], lw=2, label=LABEL[key])
    ax.set_yscale("log")
    ax.set_xticks(sorted({int(rows[(n, "astar")]["n"]) for n in names}))
    ax.set_xlabel("Số thành phố n")
    ax.set_ylabel("Số nút đã mở rộng (thang log)")
    ax.set_title("Số nút được mở rộng của UCS, Greedy BFS và A* theo kích thước bài toán", fontweight="bold")
    ax.legend(loc="upper left")
    save(fig, "fig_3_1_nodes_expanded.png")


def fig_greedy(summary):
    rows = {r["dataset"]: r for r in summary if r["algorithm"] == "greedy"}
    names = SYNTHETIC + TSPLIB
    gaps = [float(rows[n]["gap_best_pct"]) for n in names]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, gaps, color=[OCHRE if n in TSPLIB else SLATE for n in names], width=0.65)
    ax.bar_label(bars, labels=[f"{g:.1f}".replace(".", ",") for g in gaps], padding=2, fontsize=9)
    ax.set_ylabel("Gap (%)")
    ax.set_xlabel("Bộ dữ liệu")
    ax.set_title("Sai khác so với nghiệm tối ưu của Greedy BFS", fontweight="bold")
    ax.tick_params(axis="x", rotation=40)
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SLATE), plt.Rectangle((0, 0), 1, 1, color=OCHRE)],
              labels=["Dữ liệu tổng hợp", "TSPLIB"], loc="upper left")
    save(fig, "fig_3_2_greedy_gap.png")


def fig_convergence(curves, summary):
    optimal = {r["dataset"]: float(r["optimal_length"]) for r in summary}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, name in zip(axes, LARGE):
        for key in ("as", "acs", "mmas"):
            mean = np.array(curves[name][key]["mean"])
            std = np.array(curves[name][key]["std"])
            x = np.arange(1, len(mean) + 1)
            ax.plot(x, mean, color=COLOR[key], lw=1.8, label=LABEL[key])
            ax.fill_between(x, mean - std, mean + std, color=COLOR[key], alpha=0.2, lw=0)
        ax.axhline(optimal[name], color=INK, ls="--", lw=1.2, label="Nghiệm tối ưu")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Vòng lặp")
        ax.set_ylabel("Độ dài tour tốt nhất")
    axes[0].legend()
    fig.suptitle("Đường hội tụ của AS, ACS và MMAS (trung bình ± 1 độ lệch chuẩn, 10 seed)", fontweight="bold")
    save(fig, "fig_3_3_aco_convergence.png")


def fig_boxplot(raw):
    fig, ax = plt.subplots(figsize=(10, 5))
    keys = ("as", "acs", "mmas")
    for i, key in enumerate(keys):
        data = [[float(r["gap_pct"]) for r in raw if r["dataset"] == n and r["algorithm"] == key] for n in TSPLIB]
        pos = np.arange(len(TSPLIB)) + (i - 1) * 0.26
        bp = ax.boxplot(data, positions=pos, widths=0.22, patch_artist=True, manage_ticks=False,
                        medianprops={"color": INK, "lw": 1.5}, flierprops={"markeredgecolor": COLOR[key], "markersize": 4})
        for patch in bp["boxes"]:
            patch.set(facecolor=COLOR[key], alpha=0.75, edgecolor=INK)
        ax.plot([], [], color=COLOR[key], lw=8, label=LABEL[key])
    ax.set_xticks(range(len(TSPLIB)), TSPLIB)
    ax.set_xlabel("Bộ dữ liệu TSPLIB")
    ax.set_ylabel("Gap (%)")
    ax.set_title("Phân bố Gap của AS, ACS và MMAS qua 10 seed", fontweight="bold")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "fig_3_4_aco_gap_boxplot.png")


def draw_tour(ax, entry, title):
    xy = np.array(entry["coords"])[entry["tour"] + entry["tour"][:1]]
    ax.plot(xy[:, 0], xy[:, 1], color=NAVY, lw=1.4, zorder=2)
    ax.scatter(xy[:, 0], xy[:, 1], s=14, color=OCHRE, zorder=3)
    start = xy[0]
    ax.scatter(*start, marker="s", s=70, color=INK, zorder=4, label="Thành phố xuất phát")
    gap = f"{entry['gap_pct']:.2f}".replace(".", ",")
    length = f"{entry['length']:,.0f}".replace(",", " ")
    ax.set_title(f"{title}\nĐộ dài {length}, Gap {gap} %", fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])


def fig_tours(tours):
    panels = [("burma14", "astar", "burma14, A* (tối ưu)"), ("eil51", "mmas", "eil51, MMAS"),
              ("berlin52", "mmas", "berlin52, MMAS"), ("kroA100", "mmas", "kroA100, MMAS")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for ax, (name, key, title) in zip(axes.ravel(), panels):
        draw_tour(ax, tours[name][key], title)
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Tour tốt nhất tìm được trên các bộ dữ liệu TSPLIB", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_3_5_best_tours_map.png")


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    summary, raw = read_csv("benchmark_summary.csv"), read_csv("benchmark_raw.csv")
    curves, tours = load_json("convergence_curves.json"), load_json("best_tours.json")
    fig_nodes(summary)
    fig_greedy(summary)
    fig_convergence(curves, summary)
    fig_boxplot(raw)
    fig_tours(tours)


if __name__ == "__main__":
    main()
