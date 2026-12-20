import csv
import math

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ui import fmt
from ui.control_panel import divider, section

METRICS = [
    ("best", "Độ dài tốt nhất"), ("optimal", "Nghiệm tối ưu"), ("gap", "Gap so với tối ưu"),
    ("runtime", "Thời gian đã chạy"), ("progress", "Nút mở rộng / vòng lặp"),
    ("tau_max", "τ<sub>max</sub> hiện tại"), ("tau_min", "τ<sub>min</sub> hiện tại"),
]
HEADERS = ["Thuật toán", "Độ dài tốt nhất", "Gap (%)", "Thời gian (s)"]
# peak_memory_kb is left out: tracemalloc is process-wide, so GUI allocations would leak into it
CSV_FIELDS = [
    "algorithm", "dataset", "length", "optimal_length", "gap_pct", "runtime_s", "seed",
    "nodes_expanded", "max_frontier", "iterations", "best_iteration", "timed_out", "optimal_proved",
]
ACTIVE_PEN = pg.mkPen("#B5800F", width=2)
PAST_PEN = pg.mkPen("#C3CBD2", width=1)


def metric_text(key, value):
    if isinstance(value, str):
        return value
    if value is None or not math.isfinite(value):
        return "–"
    if key in ("tau_max", "tau_min"):
        return f"{value:.4g}".replace(".", ",")
    unit = {"gap": " %", "runtime": " s"}.get(key, "")
    return fmt(value, 2 if unit else 1) + unit


class MetricsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(365)
        self.plot = pg.PlotWidget(background="#F8FAF9")
        self.plot.setMenuEnabled(False)
        item = self.plot.getPlotItem()
        for name in ("left", "bottom"):
            axis = item.getAxis(name)
            axis.setPen("#1D2833")
            axis.setTextPen("#1D2833")
        item.setLabel("bottom", "Vòng lặp")
        item.showGrid(x=True, y=True, alpha=0.2)
        self.ref = pg.InfiniteLine(
            angle=0, pen=pg.mkPen("#003B6F", width=1, style=Qt.PenStyle.DashLine),
            label="tối ưu {value:.0f}", labelOpts={"position": 0.2, "color": "#1D2833"},
        )
        self.plot.addItem(self.ref)
        self.ref.hide()
        self.curve = self.plot.plot(pen=ACTIVE_PEN)
        self._past = []
        self._xs, self._ys = [], []
        self._optimal = None
        self._results = []

        self._values = {}
        grid = QGridLayout()
        for row, (key, label) in enumerate(METRICS):
            value = QLabel("–")
            value.setObjectName("mono")
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(value, row, 1)
            self._values[key] = value

        self.compare_title = section("So sánh lượt chạy")
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        # algorithm names use the spare width; the three numeric columns stay content-sized
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setStretchLastSection(False)

        self.csv_button = QPushButton("Xuất CSV")
        self.chart_button = QPushButton("Xuất biểu đồ")
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.csv_button)
        buttons.addWidget(self.chart_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(section("Độ dài tốt nhất theo vòng lặp"))
        layout.addWidget(self.plot, 3)
        layout.addWidget(divider())
        layout.addWidget(section("Lượt chạy hiện tại"))
        layout.addLayout(grid)
        layout.addWidget(divider())
        layout.addWidget(self.compare_title)
        layout.addWidget(self.table, 2)
        layout.addLayout(buttons)

    def set_dataset(self, name, optimal_length):
        self.compare_title.setText(f"So sánh lượt chạy trên {name}")
        self.table.setRowCount(0)
        self._results = []
        for curve in self._past:
            self.plot.removeItem(curve)
        self._past = []
        self._optimal = optimal_length
        self.ref.setVisible(optimal_length is not None)
        if optimal_length is not None:
            self.ref.setPos(optimal_length)
        self.reset_run()

    def reset_run(self):
        self._xs, self._ys = [], []
        self.refresh()
        self.update_metrics(**{**dict.fromkeys(self._values), "optimal": self._optimal})

    def start_run(self):
        # keep the previous run as a faded reference curve
        if self._ys:
            self.curve.setPen(PAST_PEN)
            self._past.append(self.curve)
            self.curve = self.plot.plot(pen=ACTIVE_PEN)
        self.reset_run()

    def add_point(self, x, y):
        if math.isfinite(y):
            self._xs.append(x)
            self._ys.append(y)

    def set_curve(self, values):
        self._xs = list(range(1, len(values) + 1))
        self._ys = list(values)
        self.refresh()

    def refresh(self):
        self.curve.setData(self._xs, self._ys)

    def update_metrics(self, **values):
        for key, value in values.items():
            self._values[key].setText(metric_text(key, value))

    def add_result(self, result, label):
        self._results.append(result)
        row = self.table.rowCount()
        self.table.insertRow(row)
        cells = [label, fmt(result.length), fmt(result.gap_pct, 2), fmt(result.runtime_s, 2)]
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            if col:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(row, col, item)
        self.table.selectRow(row)

    def export_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_FIELDS + ["paused_s"])
            writer.writerows(
                [getattr(r, name) for name in CSV_FIELDS] + [r.extra.get("paused_s", 0.0)] for r in self._results
            )

    def export_chart(self, path):
        return self.plot.grab().save(path)
