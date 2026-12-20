import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from core.tsp import from_coords, load_dataset
from ui import ALGORITHMS
from ui.main_window import MainWindow
from ui.map_canvas import MapCanvas
from ui.sim_worker import SimWorker


def _wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication(sys.argv)
    yield app


@pytest.fixture()
def window(qapp):
    w = MainWindow()
    yield w
    w.reset()
    deadline = time.monotonic() + 10.0
    while w._thread is not None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    w.close()
    qapp.processEvents()


def test_theme_contains_exact_tokens():
    css = (APP_DIR / "ui" / "theme.qss").read_text(encoding="utf-8")
    for token in ("#F8FAF9", "#ECEFF1", "#C3CBD2", "#1D2833", "#003B6F", "#B5800F"):
        assert token in css


def test_main_window_construction(window):
    assert window.canvas is not None
    assert window.control is not None
    assert window.metrics is not None
    assert window.instance is not None
    assert window.instance.name == "berlin52"
    assert window.canvas.get_coords().shape == (window.instance.n, 2)
    assert window.control.algo_key() in ALGORITHMS
    for method in (window.run, window.reset, window.step, window.toggle_pause):
        assert callable(method)

    window.toggle_pause()
    assert not window.pause_button.isEnabled()
    window.reset()


def test_map_canvas_editing_and_overlays(qapp):
    canvas = MapCanvas()
    assert canvas.get_coords().shape == (0, 2)

    canvas.set_instance(from_coords("triangle", [(0, 0), (10, 0), (0, 10)]))
    assert canvas.get_coords().shape == (3, 2)

    assert canvas.add_city(10, 10) == 3
    np.testing.assert_array_equal(
        canvas.get_coords(),
        np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]]),
    )

    canvas.remove_city(0)
    assert canvas.get_coords().tolist() == [[10.0, 0.0], [0.0, 10.0], [10.0, 10.0]]

    canvas.set_tour([0, 1, 2])
    assert canvas._tour_item.path().elementCount() > 0

    tau = np.ones((3, 3))
    np.fill_diagonal(tau, 0.0)
    canvas.set_pheromone(tau, 0.1, 0.5)
    assert any(item.path().elementCount() > 0 for item in canvas._pher_items)

    canvas.fit_view()
    canvas.clear_overlays()
    assert canvas._tour == []
    assert canvas._pher is None


def test_main_window_runs_greedy(window, qapp):
    window.dataset_box.textActivated.emit("synthetic_6")
    assert window.instance.name == "synthetic_6"
    window.control.algo.setCurrentIndex(window.control.algo.findData("greedy"))

    window.run()
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        qapp.processEvents()
        if not window._live and window._thread is None:
            break
        time.sleep(0.005)
    assert not window._live and window._thread is None
    assert window.control.run_button.isEnabled()
    assert "synthetic_6" in window.statusBar().currentMessage()

    window.reset()


def test_sim_worker_pause_step_stop(qapp):
    inst = load_dataset("synthetic_12")
    worker = SimWorker("mmas", inst, {"iterations": 100000, "seed": 0})
    seen = []
    results = []
    first_progress = threading.Event()
    done = threading.Event()

    def on_progress(payload):
        seen.append(payload["step"])
        first_progress.set()

    def on_done(result):
        results.append(result)
        done.set()

    worker.progress.connect(on_progress, Qt.ConnectionType.DirectConnection)
    worker.done.connect(on_done, Qt.ConnectionType.DirectConnection)

    thread = threading.Thread(target=worker.run, daemon=True)
    worker.pause()
    thread.start()
    try:
        assert first_progress.wait(10.0)
        assert seen[0] == 1
        assert thread.is_alive()

        worker.step_once()
        assert _wait_for(lambda: len(seen) >= 2, timeout=10.0)
        assert thread.is_alive()

        worker.step_once()
        assert _wait_for(lambda: len(seen) >= 3, timeout=10.0)
        assert thread.is_alive()

        worker.resume()
        assert _wait_for(lambda: len(seen) >= 6, timeout=10.0)

        worker.stop()
        assert done.wait(10.0)
        thread.join(10.0)
        assert not thread.is_alive()
        assert results[0].iterations < 100000
    finally:
        worker.stop()
        worker.resume()
        thread.join(10.0)


def _run_cli(*args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "QT_QPA_PLATFORM": "offscreen"}
    return subprocess.run(
        [sys.executable, str(APP_DIR / "main.py"), *args],
        cwd=str(APP_DIR),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def test_cli_list_datasets():
    proc = _run_cli("--list-datasets")
    assert proc.returncode == 0, proc.stderr
    for name in ("synthetic_5", "synthetic_12", "burma14", "ulysses16", "eil51", "berlin52", "kroA100"):
        assert name in proc.stdout


def test_cli_run_mmas_burma14():
    proc = _run_cli("--algo", "mmas", "--dataset", "burma14", "--seed", "1", "--iterations", "20")
    assert proc.returncode == 0, proc.stderr
    assert "burma14" in proc.stdout
    assert "MMAS" in proc.stdout
