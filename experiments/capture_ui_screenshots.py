import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from PyQt6.QtCore import QEventLoop, QLocale, QTimer  # noqa: E402
from PyQt6.QtGui import QFont  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from ui.main_window import MainWindow  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "ui_screenshots"


def wait(app, cond, timeout_s=300):
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: loop.quit() if cond() else None)
    timer.start(50)
    QTimer.singleShot(int(timeout_s * 1000), loop.quit)
    loop.exec()
    timer.stop()


def settle(app, ms=300):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def shoot(app, w, algo, dataset, filename, **spins):
    w.dataset_box.setCurrentText(dataset)
    w._open("load_dataset", dataset)
    w.control.algo.setCurrentIndex(w.control.algo.findData(algo))
    for name, value in spins.items():
        w.control._spins[algo][name].setValue(value)
    w.run()
    wait(app, lambda: not w._live and w._thread is None)
    settle(app)
    w.grab().save(str(OUT / filename))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    QLocale.setDefault(QLocale(QLocale.Language.Vietnamese, QLocale.Country.Vietnam))
    app = QApplication(sys.argv)
    font = QFont("Segoe UI", 9)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(font)
    app.setStyleSheet((APP / "ui" / "theme.qss").read_text(encoding="utf-8"))
    w = MainWindow()
    w.resize(1440, 840)
    w.show()
    shoot(app, w, "mmas", "berlin52", "ui_mmas_berlin52.png", iterations=300, seed=7)
    shoot(app, w, "astar", "burma14", "ui_astar_burma14.png")


if __name__ == "__main__":
    main()
