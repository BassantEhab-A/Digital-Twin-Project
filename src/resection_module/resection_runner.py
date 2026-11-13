"""
Background resection worker.

Cutting the liver means boolean work over the whole organ and, later, distance
maps that take seconds to build. Doing that in the GUI thread would freeze the
window, so the calculation runs in a QThread exactly like the segmentation one
and reports back through Qt signals.

Nothing here imports PyVista or touches a widget: the worker only produces a
`ResectionResult` and lets the GUI decide what to draw.
"""
import traceback

from PySide6.QtCore import QObject, Signal, Slot

from src.resection_module.resection_engine import ResectionEngine


class ResectionWorker(QObject):
    """Compute one resection preview for `engine` with `cut`.

    Signals
    -------
    progress(step, total, message)
    finished(ResectionResult)
    failed(str) : 'ErrorType: message' + blank line + full traceback
    """

    progress = Signal(int, int, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, engine: ResectionEngine, cut, margin_mm: float = 0.0):
        super().__init__()
        self.engine = engine
        self.cut = cut
        self.margin_mm = float(margin_mm)

    @Slot()
    def run(self):
        try:
            self.progress.emit(0, 1, f"Computing '{self.cut.label}'...")
            result = self.engine.plan(self.cut, margin_mm=self.margin_mm)
            self.progress.emit(1, 1, "Resection computed.")
            self.finished.emit(result)
        except Exception as error:
            details = traceback.format_exc()
            print(details)
            self.failed.emit(f"{type(error).__name__}: {error}\n\n{details}")
