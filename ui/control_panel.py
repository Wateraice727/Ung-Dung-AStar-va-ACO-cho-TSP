from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from ui import ALGORITHMS, fmt

# name: (label, min, max, decimals, step); decimals 0 means integer
FIELDS = {
    "n_ants": ("Số kiến", 1, 10000, 0, 1),
    "alpha": ("α, trọng số pheromone", 0.0, 10.0, 2, 0.1),
    "beta": ("β, trọng số heuristic", 0.0, 20.0, 2, 0.1),
    "rho": ("ρ, tốc độ bay hơi", 0.001, 1.0, 3, 0.01),
    "Q": ("Q, lượng pheromone", 0.01, 10000.0, 2, 0.1),
    "xi": ("ξ, bay hơi cục bộ", 0.0, 1.0, 2, 0.01),
    "q0": ("q<sub>0</sub>, ngưỡng khai thác", 0.0, 1.0, 2, 0.01),
    "p_best": ("p<sub>best</sub>, xác suất chọn lại", 0.001, 0.999, 3, 0.01),
    "iterations": ("Số vòng lặp", 1, 100000, 0, 50),
    "seed": ("Seed ngẫu nhiên", 0, 2**31 - 1, 0, 1),
    "time_limit_s": ("Giới hạn thời gian (s)", 0.1, 3600.0, 1, 10.0),
}
# None means "let the algorithm pick" (n_ants = n)
PAGES = {
    "search": {"time_limit_s": 300.0},
    "as": {"n_ants": None, "alpha": 1.0, "beta": 3.0, "rho": 0.5, "Q": 1.0, "iterations": 500, "seed": 0},
    "acs": {"n_ants": 10, "alpha": 1.0, "beta": 3.0, "rho": 0.1, "xi": 0.1, "q0": 0.9, "iterations": 500, "seed": 0},
    "mmas": {"n_ants": None, "alpha": 1.0, "beta": 3.0, "rho": 0.02, "p_best": 0.05, "iterations": 500, "seed": 0},
}


def section(text):
    label = QLabel(text)
    label.setObjectName("section")
    return label


def divider():
    line = QFrame()
    line.setObjectName("divider")
    line.setFixedHeight(1)
    return line


def page_of(key):
    return key if key in PAGES else "search"


def make_spin(name, default):
    _, lo, hi, decimals, step = FIELDS[name]
    spin = QSpinBox() if decimals == 0 else QDoubleSpinBox()
    if decimals:
        spin.setDecimals(decimals)
    if default is None:
        lo = 0
        spin.setSpecialValueText("Bằng n")
    spin.setRange(lo, hi)
    spin.setSingleStep(step)
    spin.setValue(default or 0)
    spin.setAlignment(Qt.AlignmentFlag.AlignRight)
    return spin


class ControlPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(260)
        self.algo = QComboBox()
        for key, spec in ALGORITHMS.items():
            self.algo.addItem(spec[3], key)
        self.stack = QStackedWidget()
        self._spins = {}
        for page, defaults in PAGES.items():
            widget = QWidget()
            form = QFormLayout(widget)
            form.setContentsMargins(0, 0, 0, 0)
            self._spins[page] = {}
            for name, default in defaults.items():
                spin = make_spin(name, default)
                form.addRow(QLabel(FIELDS[name][0]), spin)
                self._spins[page][name] = spin
            self.stack.addWidget(widget)
        self.algo.currentIndexChanged.connect(
            lambda: self.stack.setCurrentIndex(list(PAGES).index(page_of(self.algo_key())))
        )
        self.algo.setCurrentIndex(list(ALGORITHMS).index("mmas"))

        self._info = {}
        info = QGridLayout()
        for row, (key, label) in enumerate([
            ("name", "Tên"), ("n", "Số thành phố"),
            ("optimal", "Nghiệm tối ưu đã biết"), ("type", "Kiểu khoảng cách"),
        ]):
            value = QLabel("–")
            value.setObjectName("mono")
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            info.addWidget(QLabel(label), row, 0)
            info.addWidget(value, row, 1)
            self._info[key] = value

        self.run_button = QPushButton("Chạy mô phỏng")
        self.run_button.setObjectName("primary")
        self.reset_button = QPushButton("Đặt lại")
        self.save_button = QPushButton("Lưu cấu hình")
        buttons = QHBoxLayout()
        buttons.addWidget(self.reset_button)
        buttons.addWidget(self.save_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(section("Thuật toán"))
        layout.addWidget(self.algo)
        layout.addWidget(divider())
        layout.addWidget(self.stack)
        layout.addWidget(divider())
        layout.addWidget(section("Bộ dữ liệu đang mở"))
        layout.addLayout(info)
        layout.addStretch(1)
        layout.addWidget(self.run_button)
        layout.addLayout(buttons)

    def algo_key(self):
        return self.algo.currentData()

    def params(self):
        key = self.algo_key()
        spins = self._spins[page_of(key)].items()
        return key, {n: s.value() for n, s in spins if not (s.specialValueText() and s.value() == 0)}

    def set_dataset(self, name, n, edge_weight_type, optimal_length):
        self._info["name"].setText(name)
        self._info["n"].setText(str(n))
        self._info["optimal"].setText(fmt(optimal_length, 0))
        self._info["type"].setText(edge_weight_type or "–")
