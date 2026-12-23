"""The resection workflow through the real main window: cut, validate, save."""
import json
import time

import numpy as np
import pytest

from src.core.medical_volume import MedicalVolume


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _liver():
    z, y, x = np.mgrid[:36, :40, :44]
    inside = ((z - 18) / 13) ** 2 + ((y - 20) / 14) ** 2 + ((x - 22) / 16) ** 2 <= 1
    return inside.astype(np.uint8)


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from src.gui.main_window import MainWindow
    monkeypatch.chdir(tmp_path)                       # results/ is written here

    def refuse(*args, **_):
        raise AssertionError(f"Unexpected dialog: {args[1:]}")
    monkeypatch.setattr(QMessageBox, "critical", refuse)
    geometry = ((2.0, 2.0, 2.5), (-40.0, -35.0, 10.0), (1, 0, 0, 0, 1, 0, 0, 0, 1))
    window = MainWindow()
    ct = MedicalVolume(_liver().astype(np.int16) * 100, *geometry)
    window.case_manager.set_nifti_case(tmp_path / "phantom.nii.gz", ct)
    window._display_loaded_volume(ct)
    window.case_manager.masks["liver"] = MedicalVolume(_liver(), *geometry)
    window._show_masks()
    yield window
    window.close()


def _wait(app, done, seconds=20):
    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    assert done()


def _save(app, controller):
    controller.save_resection()
    folder = controller.case_manager.get_results_directory() / "resection"
    _wait(app, (folder / "resection_report.json").exists)
    return folder, json.loads((folder / "resection_report.json").read_text(encoding="utf-8"))


def test_plane_cut_is_validated_and_saved(app, window):
    controller = window.resection_controller
    controller.start_resection()
    result = controller.resection["result"]
    assert not result.validated
    assert result.retained_ml == pytest.approx(result.removed_ml, rel=0.15)
    # The sliders are debounced: a plane that has not settled yet is not saved.
    _wait(app, lambda: controller.resection["assessment"] is not None)

    folder, report = _save(app, controller)
    assert controller.resection["result"].validated
    assert {"removed_mask.nii.gz", "remnant_mask.nii.gz"} <= {p.name for p in folder.iterdir()}
    assert report["cut_assessment"]["level"] == "UNKNOWN"          # no vascular graphs here
    assert report["safety_vascular_level"] == "UNKNOWN"


def test_brush_stroke_undo_redo_and_save(app, window):
    controller = window.resection_controller
    controller.start_resection()
    combo = window.resection_tab.method_combo
    combo.setCurrentIndex(next(i for i in range(combo.count()) if combo.itemData(i) == "brush"))
    assert window.resection_tab.method() == "brush"
    center = controller.resection["center"]
    controller._on_brush_stroke(np.array([center + (0, 0, 30.0), center + (6.0, 0, 30.0)]),
                                np.array([[0, 0, -1.0], [0, 0, -1.0]]))
    session = controller.resection["brush"]
    removed = int(session.removed.sum())
    assert removed > 0
    controller.brush_undo()
    assert not session.removed.any()
    controller.brush_redo()
    assert int(session.removed.sum()) == removed
    _, report = _save(app, controller)
    assert controller.resection["result"].validation.passed
    assert report["cut_assessment"]["level"] == "UNKNOWN"


def test_ending_the_resection_restores_the_liver(app, window):
    controller = window.resection_controller
    controller.start_resection()
    controller.end_resection()
    assert controller.resection is None
    controller.start_resection()                                   # can be started again
    assert controller.resection["result"] is not None


# ---------------------------------------------------------------- mouse tools
class _Mouse:
    """Sends VTK mouse events to the 3D view, in fractions of its size."""

    def __init__(self, view):
        self.iren = view.plotter.iren.interactor
        self.size = view.plotter.render_window.GetSize()

    def __call__(self, event, x=0.5, y=0.5, ctrl=False):
        self.iren.SetEventInformation(int(x * self.size[0]), int(y * self.size[1]), int(ctrl), 0)
        self.iren.InvokeEvent(event)


@pytest.fixture
def shown(app, window):
    """The window with a resection started, visible to Qt but not on the screen."""
    from PySide6.QtCore import Qt
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.show()
    view = window.viewer.view_3d
    _wait(app, lambda: view._scene_ready)
    window.resection_controller.start_resection()
    return window


def _choose(window, method):
    combo = window.resection_tab.method_combo
    combo.setCurrentIndex(combo.findData(method))


def test_brush_with_the_mouse(app, shown):
    tab = shown.resection_tab
    _choose(shown, "brush")
    tab.brush_button.setChecked(True)
    mouse = _Mouse(shown.viewer.view_3d)
    radius, depth = tab.brush_radius(), tab.brush_depth()
    mouse("MouseWheelForwardEvent")
    mouse("MouseWheelForwardEvent", ctrl=True)
    assert tab.brush_radius() == pytest.approx(1.1 * radius, abs=0.06)
    assert tab.brush_depth() == pytest.approx(depth + 1.0, abs=0.06)

    session = shown.resection_controller.resection["brush"]
    camera = shown.viewer.view_3d.plotter.camera.position
    mouse("MouseMoveEvent")
    assert not session.removed.any()                               # hovering cuts nothing
    mouse("LeftButtonPressEvent")
    mouse("MouseMoveEvent", 0.55, 0.52)
    mouse("LeftButtonReleaseEvent", 0.55, 0.52)
    assert session.removed.any() and len(session.history) == 1
    assert shown.viewer.view_3d.plotter.camera.position == camera  # the drag did not rotate it

    tab.brush_button.setChecked(False)
    mouse("LeftButtonPressEvent")
    mouse("LeftButtonReleaseEvent")
    assert len(session.history) == 1                               # switched off


def test_freehand_with_the_mouse(app, shown):
    tab, controller = shown.resection_tab, shown.resection_controller
    _choose(shown, "freehand")
    tab.draw_button.setChecked(True)
    mouse = _Mouse(shown.viewer.view_3d)
    angles = np.linspace(0, 2 * np.pi, 40)
    path = [(0.5 + 0.07 * np.cos(a), 0.5 + 0.07 * np.sin(a)) for a in angles]
    mouse("LeftButtonPressEvent", *path[0])
    for point in path[1:]:
        mouse("MouseMoveEvent", *point)
    mouse("LeftButtonReleaseEvent", *path[-1])
    assert controller.resection["contour_report"].passed
    controller.apply_freehand_cut()
    result = controller.resection["result"]
    assert result.validated and result.validation.passed and result.removed_ml > 0
    assert not tab.draw_button.isChecked()
