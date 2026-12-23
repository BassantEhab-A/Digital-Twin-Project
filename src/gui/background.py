"""Run slow, read-only computations outside the GUI thread, one at a time.

keeps the window from freezing while the app checks which vessels a cut damages.
That check takes seconds on a real case. If it ran in the GUI thread, 
the window would stop responding each time you moved the plane.
"""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QThread, Signal, Slot


class _Worker(QObject):
    done = Signal(object, object, object)       # token, result, error

    @Slot(object, object)
    def run(self, token, job):
        try:
            result, error = job(), None
        except Exception as exc:
            traceback.print_exc()
            result, error = None, exc
        self.done.emit(token, result, error)


class BackgroundRunner(QObject):
    """submit(token, job) -> finished(token, result, error) in the GUI thread.

    `job` takes no argument, must not touch any widget, and must only read data
    that the GUI thread no longer changes (see CaseManager.snapshot).
    """
    finished = Signal(object, object, object)
    _start = Signal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._waiting = None
        self._busy = False
        self._thread = QThread(self)
        self._worker = _Worker()
        self._worker.moveToThread(self._thread)
        self._start.connect(self._worker.run)
        self._worker.done.connect(self._on_done)
        self._thread.start()

    def submit(self, token, job) -> None:
        self._waiting = (token, job)
        self._launch()

    def cancel_waiting(self) -> None:
        self._waiting = None

    def _launch(self) -> None:
        if not self._busy and self._waiting is not None:
            (token, job), self._waiting = self._waiting, None
            self._busy = True
            self._start.emit(token, job)

    @Slot(object, object, object)
    def _on_done(self, token, result, error):
        self._busy = False
        self._launch()                          # the newest request goes first
        self.finished.emit(token, result, error)

    def shutdown(self) -> None:
        """Wait for the running job: killing a thread in native code is not safe."""
        self.cancel_waiting()
        self._thread.quit()
        self._thread.wait()
