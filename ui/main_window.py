import dataclasses
import json
import math
import time

from PyQt6.QtCore import Qt, QThread
from PyQt6.QtGui import QAction, QActionGroup
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDockWidget, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel,
    QMainWindow, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from ui import ALGORITHMS, fmt, is_aco
from ui.control_panel import ControlPanel
from ui.map_canvas import MapCanvas
from ui.metrics_panel import MetricsPanel
from ui.sim_worker import SimWorker

FRAME_S = 0.033
MAX_SYNTHETIC = 1000
TOO_FEW = "Không chạy được khi có dưới 3 thành phố: thêm thành phố để tiếp tục"
BUSY = "Lượt chạy trước đang dừng, thử lại sau giây lát"
DATA_ERRORS = (ImportError, OSError, KeyError, ValueError)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bàn thí nghiệm TSP: A* và tối ưu đàn kiến")
        self.instance = None
        self._edited = False
        self._worker = self._thread = None
        self._live = self._closing = False
        self._paused = self._stepping = False
        self._last = None
        self._last_paint = self._t0 = 0.0
        self._algo, self._dataset, self._total, self._n = "mmas", "–", None, 0

        self.canvas = MapCanvas()
        self.control = ControlPanel()
        self.metrics = MetricsPanel()

        self.pause_button = QPushButton("Tạm dừng")
        self.step_button = QPushButton("Bước kế")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.readout = QLabel("0 / 500")
        self.readout.setObjectName("mono")
        self.readout.setMinimumWidth(110)
        self.readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        playback = QFrame()
        playback.setObjectName("playback")
        bar = QHBoxLayout(playback)
        bar.setContentsMargins(10, 6, 10, 6)
        for w in (self.pause_button, self.step_button):
            bar.addWidget(w)
        bar.addWidget(self.slider, 1)
        bar.addWidget(self.readout)

        central = QWidget()
        column = QVBoxLayout(central)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.canvas, 1)
        column.addWidget(playback)
        self.setCentralWidget(central)

        self.left_dock = self._dock("Thuật toán và tham số", self.control, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.right_dock = self._dock("Hội tụ", self.metrics, Qt.DockWidgetArea.RightDockWidgetArea)
        self.resizeDocks([self.left_dock, self.right_dock], [260, 330], Qt.Orientation.Horizontal)

        self.thread_label = QLabel()
        self.city_label = QLabel("0 thành phố")
        self.statusBar().addPermanentWidget(self.thread_label)
        self.statusBar().addPermanentWidget(self.city_label)

        self._build_actions()
        self.control.run_button.clicked.connect(lambda: self.run())
        self.control.reset_button.clicked.connect(self.reset)
        self.control.save_button.clicked.connect(self.save_config)
        self.metrics.csv_button.clicked.connect(self.export_csv)
        self.metrics.chart_button.clicked.connect(self.export_chart)
        self.pause_button.clicked.connect(self.toggle_pause)
        self.step_button.clicked.connect(self.step)
        self.canvas.citiesChanged.connect(self._on_cities_changed)
        self.dataset_box.textActivated.connect(lambda name: self._open("load_dataset", name))

        self._set_running(False)
        self._reset_view()
        self._load_default()

    def _dock(self, title, widget, area):
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable | QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(area, dock)
        return dock

    def _action(self, text, slot=None, checkable=False):
        action = QAction(text, self)
        action.setCheckable(checkable)
        if slot:
            action.triggered.connect(slot)
        return action

    def _build_actions(self):
        tsplib = self._action("Nạp tệp TSPLIB", self.open_tsplib)
        synthetic = self._action("Sinh ngẫu nhiên", self.open_synthetic)
        fit = self._action("Vừa khung", self.canvas.fit_view)
        self.pheromone_action = self._action("Vết pheromone", checkable=True)
        self.pheromone_action.setChecked(True)
        self.pheromone_action.toggled.connect(self.canvas.set_pheromone_visible)

        modes = QActionGroup(self)
        mode_actions = []
        for mode, text in (("add", "Thêm thành phố"), ("drag", "Kéo thả"), ("delete", "Xóa")):
            action = self._action(text, lambda _, m=mode: self.canvas.set_mode(m), checkable=True)
            modes.addAction(action)
            mode_actions.append(action)
        mode_actions[0].setChecked(True)

        menu = self.menuBar()
        file_menu = menu.addMenu("Tệp")
        file_menu.addAction(tsplib)
        file_menu.addAction(self._action("Lưu cấu hình", self.save_config))
        file_menu.addAction(self._action("Xuất CSV", self.export_csv))
        file_menu.addAction(self._action("Xuất biểu đồ", self.export_chart))
        file_menu.addSeparator()
        file_menu.addAction(self._action("Thoát", self.close))
        data_menu = menu.addMenu("Dữ liệu")
        data_menu.addActions([synthetic, tsplib])
        data_menu.addSeparator()
        data_menu.addActions(mode_actions)
        algo_menu = menu.addMenu("Thuật toán")
        for i, spec in enumerate(ALGORITHMS.values()):
            algo_menu.addAction(self._action(spec[3], lambda _, i=i: self.control.algo.setCurrentIndex(i)))
        algo_menu.addSeparator()
        algo_menu.addAction(self._action("Chạy mô phỏng", lambda: self.run()))
        algo_menu.addAction(self._action("Đặt lại", self.reset))
        view_menu = menu.addMenu("Hiển thị")
        view_menu.addActions([self.pheromone_action, fit])
        view_menu.addSeparator()
        view_menu.addActions([self.left_dock.toggleViewAction(), self.right_dock.toggleViewAction()])

        toolbar = self.addToolBar("Công cụ")
        toolbar.setObjectName("tools")
        toolbar.setMovable(False)
        toolbar.addActions(mode_actions)
        toolbar.addSeparator()
        toolbar.addWidget(QLabel("Bộ dữ liệu "))
        self.dataset_box = QComboBox()
        self.dataset_box.setMinimumWidth(160)
        toolbar.addWidget(self.dataset_box)
        toolbar.addActions([synthetic, tsplib])
        toolbar.addSeparator()
        toolbar.addActions([fit, self.pheromone_action])

    def _load_default(self):
        try:
            from core.tsp import list_datasets
            names = [d["name"] for d in list_datasets()]
        except DATA_ERRORS:
            return
        self.dataset_box.addItems(names)
        if "berlin52" in names:
            self.dataset_box.setCurrentText("berlin52")
            self._open("load_dataset", "berlin52")

    def _open(self, loader, *args):
        try:
            from core import tsp
            instance = getattr(tsp, loader)(*args)
        except DATA_ERRORS as e:
            self.statusBar().showMessage(f"Không nạp được dữ liệu: {e}")
            return
        self._stop_worker()
        self.instance, self._edited = instance, False
        self.canvas.set_instance(instance)
        self.control.set_dataset(instance.name, instance.n, instance.edge_weight_type, instance.optimal_length)
        self.metrics.set_dataset(instance.name, instance.optimal_length)
        self.city_label.setText(f"{instance.n} thành phố")
        self._reset_view()
        self.statusBar().showMessage(f"Đã mở {instance.name}")

    def open_tsplib(self):
        path, _ = QFileDialog.getOpenFileName(self, "Nạp tệp TSPLIB", "", "TSPLIB (*.tsp);;Tất cả tệp (*)")
        if path:
            self._open("load_tsplib", path)

    def open_synthetic(self):
        n, ok = QInputDialog.getInt(self, "Sinh ngẫu nhiên", "Số thành phố", 30, 3, MAX_SYNTHETIC)
        if ok:
            self._open("generate_synthetic", n)

    def _dataset_name(self):
        if self.instance is None:
            return "bản đồ tự tạo"
        return f"{self.instance.name} (đã sửa)" if self._edited else self.instance.name

    def _on_cities_changed(self):
        self._edited = True
        n = len(self.canvas.get_coords())
        name = self._dataset_name()
        self.control.set_dataset(name, n, "EUC_2D", None)
        self.metrics.set_dataset(name, None)
        self.city_label.setText(f"{n} thành phố")
        self._reset_view()

    def _run_instance(self):
        if self.instance is not None and not self._edited:
            return self.instance
        from core.tsp import from_coords
        return from_coords(self._dataset_name(), self.canvas.get_coords())

    def run(self, start_paused=False):
        if self._live:
            return
        if self._thread is not None:
            self.statusBar().showMessage(BUSY)
            return
        if len(self.canvas.get_coords()) < 3:
            self.statusBar().showMessage(TOO_FEW)
            return
        try:
            instance = self._run_instance()
        except ImportError as e:
            self.statusBar().showMessage(f"Không nạp được mô-đun tính toán: {e}")
            return
        key, params = self.control.params()
        self._algo, self._dataset, self._n = key, instance.name, instance.n
        self._total = params.get("iterations")
        self._reset_view()
        self.metrics.start_run()
        self.metrics.update_metrics(optimal=instance.optimal_length)

        worker, thread = SimWorker(key, instance, params), QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_progress)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.done.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._worker, self._thread, self._live = worker, thread, True
        if start_paused:
            # hold at the first callback so the first frame shown is iteration 1
            self._set_paused(True)
            self._stepping = True
            worker.pause()
        self._t0 = time.monotonic()
        self._set_running(True)
        thread.start()
        self.statusBar().showMessage(f"Đang chạy {self._short()} trên {self._dataset}...")

    def toggle_pause(self):
        if not self._live:
            return
        if self._paused:
            self._worker.resume()
            self._set_paused(False)
            self.statusBar().showMessage(f"Đang chạy {self._short()} trên {self._dataset}...")
            return
        self._worker.pause()
        self._set_paused(True)
        step = self._last["step"] if self._last else 0
        self.statusBar().showMessage(f"Đã tạm dừng ở vòng lặp {step}")
        if self._last:
            self._paint()

    def step(self):
        if not self._live:
            self.run(start_paused=True)
            return
        self._set_paused(True)
        self._stepping = True
        self._worker.step_once()

    def reset(self):
        self._stop_worker()
        self._reset_view()
        self.statusBar().showMessage("Đã đặt lại lượt chạy")

    def _stop_worker(self):
        # the backend only sees stop_check between iterations, so never block the UI waiting for it
        if self._live:
            self._worker.stop()
            self._finish()

    def _finish(self):
        self._live = False
        self._set_running(False)
        self._set_paused(False)

    def _on_thread_finished(self):
        self._worker = self._thread = None
        if self._closing:
            self.close()
            # a window hidden before closing never fires quit-on-last-window-closed
            if QApplication.quitOnLastWindowClosed():
                QApplication.quit()

    def _current(self):
        return self._live and self.sender() is self._worker

    def _set_running(self, running):
        self.canvas.editable = not running
        self.control.run_button.setEnabled(not running)
        self.pause_button.setEnabled(running)
        self.thread_label.setText("Luồng tính toán đang hoạt động" if running else "Luồng tính toán đang nghỉ")

    def _set_paused(self, paused):
        self._paused = paused
        self._stepping = False
        self.pause_button.setText("Tiếp tục" if paused else "Tạm dừng")

    def _short(self):
        return ALGORITHMS[self._algo][2]

    def _gap(self, length):
        opt = self.instance.optimal_length if self.instance is not None and not self._edited else None
        return (length - opt) / opt * 100 if opt and math.isfinite(length) else None

    def _reset_view(self):
        self._last = None
        self.canvas.clear_overlays()
        self.metrics.reset_run()
        key, params = self.control.params()
        self._show_state(key, 0, math.inf, None, None, params.get("iterations"))

    def _show_state(self, key, step, length, gap, best_step, total):
        aco = is_aco(key)
        progress = f"{step} / {total}" if aco else f"{fmt(step, 0)} nút"
        self.slider.setRange(0, total or 0)
        self.slider.setValue(step if aco else 0)
        self.readout.setText(progress)
        self.canvas.set_hud([
            ("Bộ dữ liệu", self._dataset_name()),
            ("Thuật toán", ALGORITHMS[key][2]),
            ("Vòng lặp" if aco else "Nút đã mở rộng", progress),
            ("Độ dài tốt nhất", fmt(length)),
            ("Gap", f"{fmt(gap, 2)} %" if gap is not None else "–"),
            ("Đạt tại vòng" if aco else "Đạt tại nút", fmt(best_step, 0)),
        ])
        self.metrics.update_metrics(best=length, gap=gap, progress=progress)

    def _on_progress(self, payload):
        if not self._current():
            return
        if payload["kind"] == "aco":
            self.metrics.add_point(payload["step"], payload["length"])
        self._last = payload
        if self._paused or time.monotonic() - self._last_paint >= FRAME_S:
            self._paint()

    def _paint(self):
        p = self._last
        self._last_paint = time.monotonic()
        aco = p["kind"] == "aco"
        self.canvas.set_tour(p["tour"], closed=aco or len(p["tour"]) == self._n)
        if aco:
            self.canvas.set_pheromone(p["pheromone"], p["tau_min"], p["tau_max"])
            self.metrics.refresh()
        self._show_state(self._algo, p["step"], p["best"], self._gap(p["best"]), p["best_step"], self._total)
        self.metrics.update_metrics(
            runtime=time.monotonic() - self._t0 - self._worker.blocked_s,
            tau_max=p.get("tau_max"), tau_min=p.get("tau_min"),
        )
        k, total = p["step"], self._total
        if self._paused:
            # signals queued before the pause still arrive, so only a requested step reads as a step
            text = f"Vòng lặp {k} / {total}" if aco else f"Vòng lặp {k}"
            self.statusBar().showMessage(text if self._stepping else f"Đã tạm dừng ở vòng lặp {k}")
        elif aco:
            self.statusBar().showMessage(f"Đang chạy {self._short()} trên {self._dataset}, vòng lặp {k} / {total}")

    def _on_done(self, result):
        if not self._current():
            return
        if self._last:
            self._paint()
        self._finish()
        self._last = None
        label, note = self._short(), ", đã hết giới hạn thời gian" if result.timed_out else ""
        paused = self._worker.timed_hold_s
        if paused > 0:
            # the backend clock keeps running while the worker is held, so take that time back out
            result = dataclasses.replace(
                result, runtime_s=max(0.0, result.runtime_s - paused), extra={**result.extra, "paused_s": paused},
            )
            label += " (có tạm dừng)"
            note += f", đã trừ {fmt(paused, 2)} s tạm dừng"
        if result.tour:
            self.canvas.set_tour(result.tour)
        if result.convergence:
            self.metrics.set_curve(result.convergence)
        aco = is_aco(self._algo)
        step = (result.iterations if aco else result.nodes_expanded) or 0
        self._show_state(self._algo, step, result.length, result.gap_pct, result.best_iteration, self._total)
        # only MMAS reports τ bounds in extra, so AS/ACS keep their last live values
        taus = {k: result.extra[k] for k in ("tau_max", "tau_min") if result.extra.get(k) is not None}
        self.metrics.update_metrics(runtime=result.runtime_s, **taus)
        self.metrics.add_result(result, label)
        self.statusBar().showMessage(
            f"Hoàn tất {self._short()} trên {self._dataset}: độ dài tốt nhất {fmt(result.length)}{note}"
        )

    def _on_failed(self, message):
        if not self._current():
            return
        self._finish()
        self.statusBar().showMessage(f"Lỗi khi chạy {self._short()}: {message}")

    def save_config(self):
        path, _ = QFileDialog.getSaveFileName(self, "Lưu cấu hình", "cau_hinh.json", "JSON (*.json)")
        if not path:
            return
        key, params = self.control.params()
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"algorithm": key, "dataset": self._dataset_name(), "params": params}, f,
                          ensure_ascii=False, indent=2)
        except OSError as e:
            self.statusBar().showMessage(f"Không lưu được cấu hình: {e}")
            return
        self.statusBar().showMessage(f"Đã lưu cấu hình vào {path}")

    def export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Xuất CSV", "so_sanh.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            self.metrics.export_csv(path)
        except OSError as e:
            self.statusBar().showMessage(f"Không xuất được CSV: {e}")
            return
        self.statusBar().showMessage(f"Đã xuất CSV vào {path}")

    def export_chart(self):
        path, _ = QFileDialog.getSaveFileName(self, "Xuất biểu đồ", "hoi_tu.png", "Ảnh PNG (*.png)")
        if not path:
            return
        if self.metrics.export_chart(path):
            self.statusBar().showMessage(f"Đã xuất biểu đồ vào {path}")
        else:
            self.statusBar().showMessage(f"Không xuất được biểu đồ vào {path}")

    def closeEvent(self, event):
        if self._thread is not None:
            # hide now and close for real once the worker thread has returned
            self._closing = True
            self._stop_worker()
            self.hide()
            event.ignore()
            return
        super().closeEvent(event)
