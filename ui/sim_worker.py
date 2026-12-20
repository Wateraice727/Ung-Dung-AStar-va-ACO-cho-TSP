import threading
import time

from PyQt6.QtCore import QObject, pyqtSignal

from ui import is_aco, load_runner

EMIT_S = 0.02


class SimWorker(QObject):
    progress = pyqtSignal(dict)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, algo, instance, params):
        super().__init__()
        self.algo, self.instance, self.params = algo, instance, params
        self.blocked_s = self._last_hold = 0.0
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._running.set()
        self._stopped = threading.Event()
        self._single = False
        self._last_emit = 0.0
        self._best, self._best_step = float("inf"), None

    def pause(self):
        with self._lock:
            self._single = False
            self._running.clear()

    def resume(self):
        with self._lock:
            self._single = False
            self._running.set()

    def step_once(self):
        with self._lock:
            self._single = True
            self._running.set()

    def stop(self):
        with self._lock:
            self._stopped.set()
            self._running.set()

    @property
    def timed_hold_s(self):
        # search runners stop their clock before the final callback, so its hold was never timed
        return self.blocked_s if is_aco(self.algo) else self.blocked_s - self._last_hold

    def run(self):
        try:
            callback = self._on_aco if is_aco(self.algo) else self._on_search
            result = load_runner(self.algo)(
                self.instance, step_callback=callback, stop_check=self._stopped.is_set, **self.params
            )
        except Exception as e:  # reported in the status bar instead of killing the thread silently
            self.failed.emit(f"{type(e).__name__}: {e}")
        else:
            self.done.emit(result)

    def _emit(self, step, make):
        self._last_emit = time.monotonic()
        self.progress.emit({**make(), "step": step, "best": self._best, "best_step": self._best_step})

    def _report(self, step, length, make, final=False):
        # payloads are built only when emitted, since ACO copies the whole pheromone matrix
        if length < self._best:
            self._best, self._best_step = length, step
        held = not self._running.is_set()
        self._last_hold = 0.0
        if held:
            self._emit(step, make)
            t = time.perf_counter()
            self._running.wait()
            self._last_hold = time.perf_counter() - t
            self.blocked_s += self._last_hold
        with self._lock:
            if self._single and not self._stopped.is_set():
                self._single = False
                self._running.clear()
        if not held and (final or time.monotonic() - self._last_emit >= EMIT_S):
            self._emit(step, make)

    def _on_search(self, expanded, frontier, partial_tour, best_length):
        self._report(expanded, best_length, lambda: {
            "kind": "search", "frontier": frontier, "tour": list(partial_tour), "length": best_length,
        })

    def _on_aco(self, iteration, best_tour, best_length, pheromone, tau_min, tau_max):
        self._report(iteration, best_length, lambda: {
            "kind": "aco", "tour": list(best_tour), "length": best_length,
            "pheromone": pheromone.copy(), "tau_min": tau_min, "tau_max": tau_max,
        }, final=iteration >= self.params.get("iterations", 500))
