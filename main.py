import argparse
import inspect
import sys
from pathlib import Path

from ui import ALGORITHMS, fmt, load_runner

PARAMS = ["time_limit_s", "n_ants", "alpha", "beta", "rho", "q0", "xi", "p_best", "Q", "seed", "iterations"]


def build_parser():
    p = argparse.ArgumentParser(description="Bàn thí nghiệm TSP: A* và tối ưu đàn kiến")
    p.add_argument("--gui", action="store_true", help="mở giao diện đồ họa (mặc định)")
    p.add_argument("--list-datasets", action="store_true", help="liệt kê các bộ dữ liệu có sẵn")
    p.add_argument("--algo", choices=list(ALGORITHMS), help="chạy một thuật toán trên dòng lệnh")
    p.add_argument("--dataset", default="berlin52")
    p.add_argument("--seed", type=int)
    p.add_argument("--iterations", type=int)
    p.add_argument("--time-limit", dest="time_limit_s", type=float)
    p.add_argument("--n-ants", dest="n_ants", type=int)
    p.add_argument("--alpha", type=float)
    p.add_argument("--beta", type=float)
    p.add_argument("--rho", type=float)
    p.add_argument("--q0", type=float)
    p.add_argument("--xi", type=float)
    p.add_argument("--p-best", dest="p_best", type=float)
    p.add_argument("--Q", type=float)
    return p


def print_datasets():
    from core.tsp import list_datasets
    print(f"{'Tên':<16}{'Nhóm':<14}{'n':>6}  {'Kiểu khoảng cách':<18}{'Tối ưu':>12}")
    for d in list_datasets():
        print(f"{d['name']:<16}{str(d['group']):<14}{d['n']:>6}  {d['edge_weight_type']:<18}"
              f"{fmt(d['optimal_length'], 0):>12}")


def run_cli(args):
    from core.tsp import load_dataset
    try:
        instance = load_dataset(args.dataset)
    except (OSError, ValueError) as e:
        print(f"Không nạp được bộ dữ liệu {args.dataset}: {e}", file=sys.stderr)
        return 2
    runner = load_runner(args.algo)
    accepted = inspect.signature(runner).parameters
    given = [k for k in PARAMS if getattr(args, k) is not None]
    ignored = [k for k in given if k not in accepted]
    if ignored:
        print(f"Bỏ qua tham số không dùng cho {ALGORITHMS[args.algo][3]}: {', '.join(ignored)}", file=sys.stderr)
    result = runner(instance, **{k: getattr(args, k) for k in given if k in accepted})
    rows = [
        ("Thuật toán", ALGORITHMS[args.algo][3]),
        ("Bộ dữ liệu", args.dataset),
        ("Độ dài tốt nhất", fmt(result.length, 2)),
        ("Gap (%)", fmt(result.gap_pct, 2)),
        ("Thời gian (s)", fmt(result.runtime_s, 3)),
    ]
    if result.timed_out:
        rows.append(("Ghi chú", "đã hết giới hạn thời gian"))
    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{width}} : {v}")
    return 0


def launch_gui():
    from PyQt6.QtCore import QLocale
    from PyQt6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    QLocale.setDefault(QLocale(QLocale.Language.Vietnamese, QLocale.Country.Vietnam))
    app = QApplication(sys.argv)
    app.setStyleSheet((Path(__file__).parent / "ui" / "theme.qss").read_text(encoding="utf-8"))
    window = MainWindow()
    window.resize(1440, 840)
    window.show()
    return app.exec()


def main(argv=None):
    # stdout is None under pythonw
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.list_datasets:
        print_datasets()
    elif args.algo and not args.gui:
        return run_cli(args)
    else:
        return launch_gui()
    return 0


if __name__ == "__main__":
    sys.exit(main())
