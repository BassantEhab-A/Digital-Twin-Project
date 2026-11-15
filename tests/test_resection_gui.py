"""Stage 3 - the resection UI, tested offscreen.

The VTK render window needs a GPU-usable pixel format, which a headless test
run does not have, so these tests exercise everything around it: the tab's
controls and signals, the worker thread, and the pure-geometry mesh helpers of
the 3D pane.
"""
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QThread                        # noqa: E402
from PySide6.QtWidgets import QApplication                # noqa: E402

from src.gui.tabs.resection_tab import ResectionTab, TILT_AXES  # noqa: E402
from src.resection_module.cutting_plane import (          # noqa: E402
    AXIS_NORMALS,
    CuttingPlane,
    tilt_angles,
)
from src.resection_module.geometry import with_voxel_data  # noqa: E402
from src.resection_module.resection_engine import ResectionEngine  # noqa: E402
from src.resection_module.resection_geometry import SplineCut  # noqa: E402
from src.resection_module.resection_runner import ResectionWorker  # noqa: E402
from synthetic import box_mask, make_volume               # noqa: E402

SHAPE = (14, 16, 16)


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def engine():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=(1.0, 1.5, 2.0),
                     origin=(0.0, -4.0, 6.0))
    return ResectionEngine(ct, {"liver": with_voxel_data(ct, box_mask(SHAPE, 2, 11, 3, 12, 4, 13))})


@pytest.fixture
def tab(qapp, engine):
    widget = ResectionTab()
    widget.set_case(engine)
    return widget


# ------------------------------------------------------------------- the tab
def test_without_a_case_the_tab_says_why(qapp):
    widget = ResectionTab()
    assert not widget.cut_group.isEnabled()
    assert "segment the liver" in widget.hint_label.text()
    assert widget.current_plane() is None


def test_binding_a_case_places_the_plane_on_the_liver(tab, engine):
    plane = tab.current_plane()
    assert plane is not None
    assert plane.normal == AXIS_NORMALS["axial"]
    assert np.allclose(plane.point, engine.liver_centre_mm)
    assert tab.position_slider.value == 0


def test_binding_emits_the_plane_once(qapp, engine):
    widget = ResectionTab()
    emitted = []
    widget.cut_changed.connect(emitted.append)
    widget.set_case(engine)
    assert len(emitted) == 1
    assert widget.cut_group.isEnabled()


def test_position_and_tilt_sliders_move_the_plane(tab):
    centre = np.asarray(tab.centre_mm)

    tab.tilt_sliders["X"].slider.setValue(25)
    tilted = tab.current_plane()
    assert not np.allclose(tilted.normal, AXIS_NORMALS["axial"])
    assert np.allclose(tilted.point, centre)          # no offset: still on the pivot

    tab.position_slider.slider.setValue(6)
    moved = tab.current_plane()
    # Position means millimetres along the plane's OWN normal, so tilting first
    # and sliding afterwards is what the sliders show.
    assert np.allclose(moved.point, centre + 6 * np.asarray(moved.normal))
    assert np.allclose(moved.normal, tilted.normal)   # sliding does not re-tilt


def test_slider_changes_emit_cuts(tab):
    emitted = []
    tab.cut_changed.connect(emitted.append)
    tab.position_slider.slider.setValue(-3)
    tab.tilt_sliders["Z"].slider.setValue(10)
    assert len(emitted) == 2


def test_centre_on_crosshair_moves_the_pivot(tab):
    tab.set_centre((1.0, 2.0, 3.0))
    assert tab.current_plane().point == pytest.approx((1.0, 2.0, 3.0))
    tab.set_centre(None)                      # crosshair unavailable: no change
    assert tab.current_plane().point == pytest.approx((1.0, 2.0, 3.0))


def test_region_checkboxes_report_visibility(tab):
    changes = []
    tab.region_visibility_changed.connect(lambda region, on: changes.append((region, on)))
    tab.region_checks["resected"].setChecked(False)
    assert changes == [("resected", False)]
    assert tab.visible_regions() == {
        "resected": False, "remaining": True, "margin": True, "liver": False}


def test_preview_reports_volumes_and_flr(tab, engine):
    result = engine.plan(tab.current_plane())
    tab.show_preview(result)
    text = tab.summary_label.text()
    assert f"Total liver: {result.measurements['total_liver_cm3']:.1f} cm" in text
    assert f"FLR {result.measurements['flr_percent']:.1f} %" in text


def test_preview_confirm_cancel_flow(tab, engine):
    result = engine.plan(tab.current_plane())
    assert not tab.confirm_button.isEnabled()     # nothing previewed yet

    tab.show_preview(result)
    assert tab.confirm_button.isEnabled()
    assert tab.cancel_button.isEnabled()

    engine.confirm(result)
    tab.set_confirmed(True)
    assert not tab.confirm_button.isEnabled()     # a plan is not previewed twice
    assert "confirmed" in tab.summary_label.text().lower()

    tab.reset_plan()
    assert tab.summary_label.text() == ""
    assert not tab.cancel_button.isEnabled()


def test_a_degenerate_cut_is_warned_about(tab, engine):
    tab.position_slider.slider.setValue(int(engine.plane_offset_limit_mm()))
    result = engine.plan(tab.current_plane())
    tab.show_preview(result)
    assert result.warnings
    assert "misses the organ" in tab.summary_label.text()


def test_set_case_none_drops_the_plan(qapp, engine, tab):
    tab.show_preview(engine.plan(tab.current_plane()))
    tab.set_case(None)
    assert not tab.cut_group.isEnabled()
    assert tab.current_plane() is None
    assert not tab.confirm_button.isEnabled()


# ------------------------------------------------ the cut face, flat, and its export
def test_a_preview_draws_the_cut_face_flat(tab, engine):
    result = engine.plan(tab.current_plane(), margin_mm=3.0)

    tab.show_preview(result)

    assert not tab.resectogram_view.image_label.pixmap().isNull()
    assert tab.resectogram_view.caption_label.text() == (
        f"{result.resectogram.statistics()['projected_surface_cm2']:.1f} cm²"
        " of cut face on tissue")


def test_no_preview_means_no_picture_and_no_export(qapp, engine):
    widget = ResectionTab()
    widget.set_case(engine)

    assert widget.resectogram_view.image_label.pixmap().isNull()
    assert not widget.export_button.isEnabled()


def test_cancelling_takes_the_picture_out_with_the_plan(tab, engine):
    tab.show_preview(engine.plan(tab.current_plane(), margin_mm=3.0))

    tab.reset_plan()

    assert tab.resectogram_view.image_label.pixmap().isNull()
    assert not tab.export_button.isEnabled()


def test_exporting_asks_once_per_click(tab, engine):
    requests = []
    tab.export_requested.connect(lambda: requests.append(True))
    tab.show_preview(engine.plan(tab.current_plane()))

    tab.export_button.click()

    assert requests == [True]


def test_nothing_can_be_exported_while_a_preview_is_running(tab, engine):
    tab.show_preview(engine.plan(tab.current_plane()))

    tab.set_processing(True)

    assert not tab.export_button.isEnabled()


# -------------------------------------------------------- the two surfaces
def select_method(tab, key):
    index = tab.method_combo.findData(key)
    tab.method_combo.setCurrentIndex(index)
    return index


def test_the_selector_offers_only_flat_plane_and_island(tab):
    """Phase 7 #1: the wedge and the curved surface are gone from the combo."""
    items = [(tab.method_combo.itemData(i), tab.method_combo.itemText(i))
             for i in range(1, tab.method_combo.count())]   # 0 is "None yet"

    assert items == [("plane", "Flat Plane"), ("spline", "Island")]


def test_the_tab_has_no_trace_of_the_removed_methods(tab):
    """Phase 7 #12: no slider, branch or handler of a removed method survives."""
    assert "multi_plane" not in tab.method_sliders
    assert "bezier" not in tab.method_sliders
    assert not hasattr(tab, "place_stroke")
    for i in range(tab.method_combo.count()):
        text = tab.method_combo.itemText(i).lower()
        assert "wedge" not in text and "curved" not in text


def test_the_plane_method_places_just_the_plane(tab):
    select_method(tab, "plane")
    cut = tab.current_cut()

    assert isinstance(cut, CuttingPlane)
    assert cut == tab.current_plane()


def test_the_island_reads_radius_and_depth_from_its_sliders(tab):
    select_method(tab, "spline")
    tab.method_sliders["spline"].slider.setValue(9)
    tab.depth_slider.slider.setValue(12)

    cut = tab.current_cut()

    assert isinstance(cut, SplineCut)
    assert cut.sweep_mm == 12
    assert np.allclose(cut.centre_mm, tab.current_plane().point)
    radius = np.linalg.norm(np.asarray(cut.control_points, dtype=float)
                            - cut.centre_mm, axis=1)
    assert np.allclose(radius, 9.0, atol=1e-6)        # ellipse(radius) control net


def test_only_the_current_method_shows_its_parameters(tab):
    # isHidden(), not isVisible(): the tab itself is never shown in a test, and
    # a widget inside a hidden parent reports invisible whatever its own state.
    select_method(tab, "spline")
    assert not tab.depth_slider.isHidden()

    select_method(tab, "plane")
    assert tab.depth_slider.isHidden()


def test_switching_method_emits_the_new_surface(tab):
    emitted = []
    tab.cut_changed.connect(emitted.append)

    select_method(tab, "spline")

    assert len(emitted) == 1
    assert isinstance(emitted[0], SplineCut)


# ------------------------------------------------------------ the margin
def test_the_margin_spin_gives_the_preview_its_width(tab):
    assert tab.current_margin_mm == 0.0

    tab.margin_spin.setValue(2.5)

    assert tab.current_margin_mm == 2.5
    assert tab.margin_spin.suffix() == " mm"


def test_the_summary_reports_the_at_risk_rim(tab, engine):
    select_method(tab, "plane")
    tab.margin_spin.setValue(3.0)
    result = engine.plan(tab.current_cut(), margin_mm=tab.current_margin_mm)

    tab.show_preview(result)

    assert f"{result.measurements['margin_band_cm3']:.1f}" in tab.summary_label.text()
    assert "within 3.0 mm of the surface" in tab.summary_label.text()


# ------------------------------------------------------------------ the worker
def run_worker(qapp, worker, timeout=30.0):
    """Run `worker` in a thread the way MainWindow does; return (results, failures).

    `QThread.wait()` alone cannot work here: `worker.finished -> thread.quit` is
    a queued connection, and a test has no application event loop running, so the
    loop has to be pumped by hand.
    """
    results, failures = [], []
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(results.append)
    worker.failed.connect(failures.append)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)

    thread.start()
    deadline = time.monotonic() + timeout
    while not (results or failures) and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    qapp.processEvents()
    thread.quit()
    assert thread.wait(5000), "the resection worker did not stop"
    qapp.processEvents()
    return results, failures


def test_worker_delivers_a_result(qapp, engine):
    results, failures = run_worker(qapp, ResectionWorker(engine, CuttingPlane(
        point=engine.liver_centre_mm, normal=AXIS_NORMALS["coronal"])))
    assert failures == []
    result = results[0]
    assert result.resected_voxels + result.remaining_voxels == int(
        engine.liver_mask.voxel_data.astype(bool).sum())
    assert result.partition_problems(engine.liver_mask.voxel_data) == []


def test_worker_reports_a_failure(qapp, engine):
    """A broken cut must come back as `failed`, never as a silent nothing."""
    results, failures = run_worker(qapp, ResectionWorker(engine, None))
    assert results == []
    assert failures and "Traceback" in failures[0]


def test_the_worker_computes_the_margin_it_was_given(qapp, engine):
    plane = CuttingPlane(point=engine.liver_centre_mm, normal=AXIS_NORMALS["axial"])

    results, failures = run_worker(qapp, ResectionWorker(engine, plane, margin_mm=3.0))

    assert failures == []
    assert results[0].measurements["safety_margin_mm"] == 3.0
    assert results[0].margin_band_voxels > 0


# ------------------------------------------------ planning with the mouse in 3D
def traced_loop(x=9.0, y=8.0, z=20.0, radius=6.0):
    """Clicks around a lesion on the top capsule, in patient mm.

    The liver of this synthetic case is only 10 mm across in X, so the loop
    hangs over its edge on purpose: what matters is that a drawn loop becomes a
    cut, not that the trace fits inside the organ.
    """
    angles = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
    return [(x + radius * np.cos(a), y + radius * np.sin(a), z) for a in angles]


def test_a_dragged_plane_becomes_the_cut(tab):
    point, normal = (3.0, 2.0, 11.0), (0.6, 0.0, 0.8)
    emitted = []
    tab.cut_changed.connect(emitted.append)

    tab.place_plane(point, normal)

    placed = tab.current_cut()
    assert isinstance(placed, CuttingPlane)
    assert np.allclose(placed.point, point)
    assert np.allclose(placed.normal, np.asarray(normal) / np.linalg.norm(normal))
    assert len(emitted) == 1                      # asked for a redraw, once
    assert tab.current_method == "plane"


def test_a_dragged_plane_follows_the_mouse_without_recomputing(tab):
    """The release is the expensive half; the drag must not ask for a preview."""
    emitted = []
    tab.cut_changed.connect(emitted.append)

    tab.place_plane((3.0, 2.0, 11.0), (0.6, 0.0, 0.8), announce=False)

    assert emitted == []
    assert np.allclose(tab.current_cut().point, (3.0, 2.0, 11.0))


def test_moving_a_slider_takes_the_description_back(tab):
    tab.place_plane((3.0, 2.0, 11.0), (0.6, 0.0, 0.8))
    dragged = tab.current_cut()

    tab.position_slider.slider.setValue(tab.position_slider.value + 2)

    # The sliders followed the drag to within their own resolution, so the
    # panel takes over from at most half a unit away - not from the default.
    taken = tab.current_cut()
    assert taken is not dragged
    assert (float(taken.normal_array @ dragged.normal_array)
            > np.cos(np.deg2rad(1.0)))


def test_a_dragged_plane_moves_the_sliders_with_it(tab):
    centre = np.asarray(tab.centre_mm)
    point, normal = np.asarray([3.0, 2.0, 11.0]), np.asarray([0.6, 0.0, 0.8])
    unit_normal = normal / np.linalg.norm(normal)

    tab.place_plane(tuple(point), tuple(normal))

    # The panel's controls describe the same plane, to their own resolution:
    # whole degrees and millimetres are what a QSlider can hold.
    assert tab.axis_combo.currentData() == "axial"
    rig = tab.current_plane()
    assert (float(rig.normal_array @ unit_normal)
            > np.cos(np.deg2rad(1.0)))
    assert tab.position_slider.value == pytest.approx(
        float((point - centre) @ unit_normal), abs=1.0)


def test_a_rotated_drag_decomposes_into_tilts(tab):
    normal = np.asarray([0.2, -0.5, 0.84])

    tab.place_plane((2.0, 1.0, 9.0), tuple(normal))

    rig = tab.current_plane()
    assert (float(rig.normal_array @ (normal / np.linalg.norm(normal)))
            > np.cos(np.deg2rad(1.0)))
    # Rotating is the widget's own gesture: the tilts carry the new normal, and
    # the position carries where along it the plane was left.
    offset = float((np.asarray([2.0, 1.0, 9.0]) - np.asarray(tab.centre_mm))
                   @ (normal / np.linalg.norm(normal)))
    assert tab.position_slider.value == pytest.approx(offset, abs=1.0)


def test_a_normal_beyond_every_axis_leaves_the_sliders_honest(tab):
    before = (tab.axis_combo.currentData(),
              {name: s.value for name, s in tab.tilt_sliders.items()},
              tab.position_slider.value)

    # Leaning away from all three anatomical axes at once is past the rig's
    # reach: the sliders keep their values rather than showing another plane.
    tab.place_plane((3.0, 2.0, 11.0), (-1.0, -1.0, -1.0))

    after = (tab.axis_combo.currentData(),
             {name: s.value for name, s in tab.tilt_sliders.items()},
             tab.position_slider.value)
    assert before == after
    assert np.allclose(tab.current_cut().normal,
                       np.asarray([-1.0, -1.0, -1.0]) / np.sqrt(3.0))


def test_tilt_angles_rebuild_the_normals_the_rig_can_reach():
    normals = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1),
               (1, 1, 1), (0.6, 0, 0.8), (0.2, -0.5, 0.84),
               (0.7, 0.7, 0), (0, -0.9, 0.1)]
    for normal in normals:
        axis, angles = tilt_angles(normal)
        expected = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
        plane = CuttingPlane(point=(0.0, 0.0, 0.0), normal=AXIS_NORMALS[axis])
        for name, value in angles.items():
            if value:
                plane = plane.rotated(TILT_AXES[name], value)
        assert float(plane.normal_array @ expected) \
            == pytest.approx(1.0, abs=1e-9), (normal, axis, angles)


def test_tilt_angles_refuse_a_normal_no_tilt_can_reach():
    with pytest.raises(ValueError):
        tilt_angles((-1.0, -1.0, -1.0))


def test_a_traced_loop_becomes_an_island(tab):
    emitted = []
    tab.cut_changed.connect(emitted.append)

    assert tab.place_island(traced_loop(), (0, 0, 1)) is True

    island = tab.current_cut()
    assert isinstance(island, SplineCut)
    assert np.allclose(island.normal, (0, 0, 1))       # the way the camera looked
    assert island.sweep_mm > 20.0                      # through the organ, not into it
    assert len(emitted) == 1
    assert tab.current_method == "spline"


def test_a_traced_island_hides_the_radius_it_did_not_use(tab):
    """The island is as big as the hand drew it, so a radius slider would lie."""
    select_method(tab, "spline")
    assert not tab.method_sliders["spline"].isHidden()

    tab.place_island(traced_loop(), (0, 0, 1))

    assert tab.method_sliders["spline"].isHidden()
    assert tab.depth_slider.isHidden()

    tab.tilt_sliders["X"].slider.setValue(10)     # back to the parametric island
    assert not tab.method_sliders["spline"].isHidden()
    assert isinstance(tab.current_cut(), SplineCut)


def test_a_trace_that_is_not_a_loop_is_refused(tab):
    before = tab.current_cut()
    emitted = []
    tab.cut_changed.connect(emitted.append)

    # Clicks far enough apart to survive deduplication, but close enough in
    # height that the loop they enclose is a hairline - the classic "I drew a
    # line, not a region" mistake.
    assert tab.place_island([(8.0, 7.0, 20.0), (14.0, 7.0, 20.0),
                             (11.0, 7.4, 20.0)], (0, 0, 1)) is False

    assert tab.current_cut() == before         # a refused trace leaves no mark
    assert emitted == []
    assert "not a line" in tab.summary_label.text()


def test_a_new_liver_forgets_a_cut_placed_in_3d(tab, engine):
    tab.place_plane((3.0, 2.0, 11.0), (0.6, 0.0, 0.8))

    tab.set_case(engine)

    assert np.allclose(tab.current_cut().normal, AXIS_NORMALS["axial"])


def test_the_dragged_plane_is_what_the_preview_uses(qapp, engine, tab):
    """The whole point of the tool: a plane grabbed in mm is a plane cut in voxels."""
    tab.place_plane(tuple(engine.liver_centre_mm), (0.0, 1.0, 0.0))

    result = engine.plan(tab.current_cut())

    assert result.measurements["resected_cm3"] > 0
    assert result.measurements["resected_cm3"] == pytest.approx(
        result.measurements["total_liver_cm3"] / 2, rel=0.1)


def test_taking_the_other_side_swaps_the_specimen(tab, engine):
    """A plane has two sides and the geometry does not choose; flip is the last word."""
    tab.place_plane(tuple(engine.liver_centre_mm), (0.0, 1.0, 0.0))
    requested = []
    tab.preview_requested.connect(lambda: requested.append(True))
    first = engine.plan(tab.current_cut())

    tab.flip_side()

    flipped = tab.current_cut()
    assert np.allclose(flipped.point, first.cut.point)
    assert np.allclose(flipped.normal, -np.asarray(first.cut.normal))
    assert requested == [True]
    # The two sides are the whole liver: flipping chooses, it does not resize.
    assert first.measurements["resected_cm3"] + engine.plan(flipped).measurements[
        "resected_cm3"] == pytest.approx(first.measurements["total_liver_cm3"])


# -------------------------------------------------- the accepted operations
def test_the_history_buttons_answer_the_plan(tab, engine):
    assert not tab.undo_button.isEnabled()
    assert not tab.redo_button.isEnabled()
    assert "Nothing confirmed yet" in tab.operations_label.text()

    tab.place_plane(tuple(engine.liver_centre_mm), (0.0, 1.0, 0.0))
    engine.confirm(engine.plan(tab.current_cut()))
    tab.show_plan(engine.accepted_state())

    assert tab.undo_button.isEnabled()
    assert not tab.redo_button.isEnabled()
    assert tab.operations_label.text() == "1 operation accepted: Flat plane"
    assert "Plan so far" in tab.summary_label.text()

    engine.undo()
    tab.show_plan(engine.accepted_state())

    assert not tab.undo_button.isEnabled()
    assert tab.redo_button.isEnabled()


def test_the_history_answers_an_island_plan_too(tab, engine):
    """Phase 7 #10: undo and redo are the same machinery for every method."""
    tab.place_island(traced_loop(), (0, 0, 1))
    engine.confirm(engine.plan(tab.current_cut()))
    tab.show_plan(engine.accepted_state())

    assert tab.undo_button.isEnabled()
    assert tab.operations_label.text() == "1 operation accepted: Island"

    engine.undo()
    tab.show_plan(engine.accepted_state())

    assert not tab.undo_button.isEnabled()
    assert tab.redo_button.isEnabled()


def test_clicking_the_history_buttons_asks_once(tab, engine):
    """The buttons only ask; MainWindow moves the engine and shows the result."""
    tab.place_plane(tuple(engine.liver_centre_mm), (0.0, 1.0, 0.0))
    engine.confirm(engine.plan(tab.current_cut()))
    tab.show_plan(engine.accepted_state())
    undone, redone = [], []
    tab.undo_requested.connect(lambda: undone.append(True))
    tab.redo_requested.connect(lambda: redone.append(True))

    tab.undo_button.click()
    engine.undo()
    tab.show_plan(engine.accepted_state())
    tab.redo_button.click()

    assert undone == [True]
    assert redone == [True]


def test_cancelling_a_preview_does_not_lose_the_operations(tab, engine):
    """The list is the engine's, so the panel cannot state it wrongly.

    Cancel is about the preview on screen. What the user confirmed is a fact
    about the plan, and the operations line keeps saying it even while the
    summary has gone back to empty.
    """
    tab.place_plane(tuple(engine.liver_centre_mm), (0.0, 1.0, 0.0))
    engine.confirm(engine.plan(tab.current_cut()))
    tab.show_plan(engine.accepted_state())

    tab.show_preview(engine.plan(tab.current_cut()))
    tab.reset_plan()

    assert tab.summary_label.text() == ""
    assert tab.operations_label.text().startswith("1 operation accepted")
    assert engine.history.count == 1


def test_resetting_the_plan_is_a_separate_question(tab, engine):
    """§8.2: Cancel discards a preview; Reset plan empties the accepted plan."""
    assert not tab.reset_button.isEnabled()     # an empty plan has nothing to reset

    tab.place_plane(tuple(engine.liver_centre_mm), (0.0, 1.0, 0.0))
    engine.confirm(engine.plan(tab.current_cut()))
    tab.show_plan(engine.accepted_state())
    asked = []
    tab.reset_requested.connect(lambda: asked.append(True))

    tab.reset_button.click()
    engine.cancel()
    tab.reset_plan()

    assert asked == [True]
    assert tab.operations_label.text().startswith("Nothing confirmed yet")
    assert not tab.reset_button.isEnabled()
    assert not tab.undo_button.isEnabled()


def test_every_preview_states_the_plan_it_sits_on(tab, engine):
    """§8.2: one cut's numbers and the whole plan's are different questions."""
    tab.place_plane(tuple(engine.liver_centre_mm), (0.0, 1.0, 0.0))
    engine.confirm(engine.plan(tab.current_cut()))
    tab.place_plane(tuple(engine.liver_centre_mm), (1.0, 0.0, 0.0))

    tab.show_preview(engine.plan(tab.current_cut()))

    text = tab.summary_label.text()
    assert "Plan with this cut" in text
    assert "(1 accepted operation)" in text
    assert "Plan so far" not in text     # that wording is the accepted plan's


# ------------------------------------------------------- the 3D pane's geometry
@pytest.mark.parametrize("method", ["plane", "spline"])
def test_every_method_draws_its_surface_on_the_liver(qapp, engine, tab, method):
    """The pane is handed a mesh for every method, and it is a mesh at the liver.

    What each surface *is* is tested in test_cutting_surfaces.py; here the
    question is only whether the picture MainWindow draws exists and sits where
    the organ does.
    """
    cut_surface = pytest.importorskip("src.gui.viewer.cut_surface")
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")
    select_method(tab, method)
    if method == "spline":                 # small enough to stay inside the organ
        tab.method_sliders["spline"].slider.setValue(4)
        tab.depth_slider.slider.setValue(8)

    mesh = cut_surface.build_cut_surface(tab.current_cut(), engine.ct_volume,
                                         engine.liver_mask.voxel_data)

    bounds = viewer_3d.mask_bounds_mm(engine.ct_volume, engine.liver_mask.voxel_data)
    centre = mesh.center_of_mass()
    padding = cut_surface.SURFACE_PADDING_MM
    assert mesh.n_points > 3
    assert all(lo - padding <= value <= hi + padding for (lo, hi), value
               in zip(zip(bounds[0::2], bounds[1::2]), centre))


# ----------------------------------------------------------- the trace picture
def test_a_trace_draws_the_loop_the_user_clicked():
    """The scissors show the raw clicks; closing and smoothing the gap is the cut's job."""
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")
    clicks = [(0.0, 0.0, 12.0), (15.0, 4.0, 12.0), (12.0, 18.0, 12.0), (-3.0, 14.0, 12.0)]

    mesh = viewer_3d.build_trace_mesh(clicks)

    assert np.array_equal(np.asarray(mesh.points, dtype=float), np.asarray(clicks))
    assert mesh.n_lines == len(clicks)          # ... and the loop reads as closed
    assert mesh.n_faces == 0                    # a face would promise a cut already made


def test_a_trace_of_one_click_is_nothing_to_draw():
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")

    assert viewer_3d.build_trace_mesh([]).n_points == 0
    assert viewer_3d.build_trace_mesh([(1.0, 2.0, 3.0)]).n_points == 0
    assert viewer_3d.build_trace_mesh([(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)]).n_lines == 1


def test_cut_plane_mesh_lies_on_the_classified_plane(qapp):
    """What the user sees must be what the voxel maths used (plan §9)."""
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")
    bounds = (-40.0, 40.0, -60.0, 60.0, -20.0, 20.0)
    point, normal = (3.0, -2.0, 5.0), (0.4, -0.5, 0.77)
    mesh = viewer_3d.build_cutting_plane_mesh(point, normal, bounds)

    offsets = np.asarray(mesh.points) - np.asarray(point)
    assert np.abs(offsets @ np.asarray(normal)).max() < 1e-5   # unit normal
    assert mesh.n_points == 4
    assert mesh.n_cells == 1
    # ...and it has to be big enough to be seen crossing the liver
    assert np.linalg.norm(mesh.points.max(axis=0) - mesh.points.min(axis=0)) > 120.0


def test_the_drawn_level_set_surface_lies_on_the_plane_that_cut_it(qapp):
    """The island is drawn from a distance map, so the same half-voxel frame the
    map measures at has to be the frame it is drawn at - otherwise the surface
    the user sees is not the surface being cut.
    """
    cut_surface = pytest.importorskip("src.gui.viewer.cut_surface")

    volume = make_volume(np.zeros((24, 40, 40), dtype=np.int16), spacing=(2.0, 1.0, 1.0))
    mask = box_mask((24, 40, 40), 4, 19, 8, 31, 6, 33)
    plane = CuttingPlane(point=volume.voxel_to_patient((34.0, 18.0, 10.5)),
                         normal=(0, 0, 1))

    mesh = cut_surface.build_level_set_surface(plane, volume, mask, samples=16)
    distance = np.asarray(mesh.points)[:, 2] - plane.point[2]

    # Half a coarse cell is millimetres wide; the residual is float32 noise.
    assert np.abs(distance).max() < 1e-4


def test_mask_bounds_follow_the_direction_matrix(qapp):
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")
    from synthetic import rotated_direction

    volume = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=(2.0, 1.0, 1.0),
                         origin=(0.0, 0.0, 0.0), direction=rotated_direction(90, "z"))
    mask = box_mask(SHAPE, 0, 0, 0, 0, 4, 5)   # 2 voxels (4 mm) in X, 1 voxel (1 mm) in Y
    xmin, xmax, ymin, ymax, zmin, zmax = viewer_3d.mask_bounds_mm(volume, mask)

    # The 90 deg rotation turns the local X extent into the patient Y axis, so a
    # box that is flat in the array is 4 mm tall and 1 mm wide in the patient.
    assert (xmax - xmin, ymax - ymin, zmax - zmin) == pytest.approx((1.0, 4.0, 1.0))


def test_a_preview_cancelled_halfway_leaves_the_plan_alone(tab, engine):
    """§12: a preview is a question, not an edit - the masks and history never move.

    Cancelling takes the previewed halves out of the panel. What the user already
    confirmed has to survive it untouched, on the original mask and with the same
    operations, or a discarded experiment would quietly change the plan.
    """
    tab.place_plane(tuple(engine.liver_centre_mm), (0.0, 1.0, 0.0))
    engine.confirm(engine.plan(tab.current_plane()))
    original_mask = np.asarray(engine.liver_mask.voxel_data) > 0
    operations = engine.history.count

    tab.show_preview(engine.plan(tab.current_plane(), margin_mm=3.0))
    tab.reset_plan()

    assert np.array_equal(np.asarray(engine.liver_mask.voxel_data) > 0, original_mask)
    assert engine.history.count == operations
    assert tab.summary_label.text() == ""
    assert not tab.export_button.isEnabled()


# ------------------------------------------ how the three overlays share tissue
ALL_REGIONS_ON = {"resected": True, "remaining": True, "margin": True, "liver": False}


def overlays(engine, margin_mm):
    """The region -> mask dict MainWindow hands the pane for one preview."""
    result = engine.plan(CuttingPlane(point=engine.liver_centre_mm,
                                      normal=AXIS_NORMALS["axial"]),
                         margin_mm=margin_mm)
    return {"resected": result.resected, "remaining": result.remaining,
            "margin": result.margin_band}


def test_the_rim_replaces_its_own_tissue_in_the_halves(qapp, engine):
    """Drawn *over* the halves the band would be buried inside the organ (plan §9)."""
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")
    masks = overlays(engine, 2.0)
    rim = masks["margin"].voxel_data > 0

    drawn = viewer_3d.overlay_masks(masks, ALL_REGIONS_ON)

    assert rim.any()
    assert not (drawn["resected"] & rim).any()
    assert not (drawn["remaining"] & rim).any()
    assert np.array_equal(drawn["margin"], rim)
    # The three actors still describe the liver exactly once, so no face is
    # drawn twice and nothing goes missing when the rim is carved out.
    liver = engine.liver_mask.voxel_data > 0
    assert np.array_equal(drawn["resected"] | drawn["remaining"] | drawn["margin"],
                          liver)
    assert not (drawn["resected"] & drawn["remaining"]).any()


def test_hiding_the_rim_gives_the_halves_their_tissue_back(qapp, engine):
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")
    masks = overlays(engine, 2.0)

    drawn = viewer_3d.overlay_masks(masks, {**ALL_REGIONS_ON, "margin": False})

    assert set(drawn) == {"resected", "remaining"}
    assert np.array_equal(drawn["resected"], masks["resected"].voxel_data > 0)
    assert np.array_equal(drawn["remaining"], masks["remaining"].voxel_data > 0)


def test_a_cut_without_a_margin_draws_two_solid_halves(qapp, engine):
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")

    drawn = viewer_3d.overlay_masks(overlays(engine, 0.0), ALL_REGIONS_ON)

    assert set(drawn) == {"resected", "remaining"}


def test_only_the_visible_structures_are_drawn(qapp, engine):
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")
    masks = overlays(engine, 2.0)

    drawn = viewer_3d.overlay_masks(masks, {**ALL_REGIONS_ON, "resected": False})

    assert set(drawn) == {"remaining", "margin"}


# ------------------------------------------------ what the mouse leaves behind
@pytest.mark.parametrize("method", ["plane", "spline"])
def test_a_dragged_plane_keeps_the_method_the_user_selected(qapp, engine, tab, method):
    """The 3D mouse places a plane, and a plane is not a reason to change the cut.

    Before, grabbing a surface in the pane wrote the method back to "flat plane":
    an island the user had chosen was replaced by whatever the drag was, so the
    second gesture after selecting a method undid the first.
    """
    select_method(tab, method)
    point, normal = (3.0, 2.0, 11.0), (0.6, 0.0, 0.8)

    tab.place_plane(point, normal)

    cut = tab.current_cut()
    assert isinstance(cut, {"plane": CuttingPlane, "spline": SplineCut}[method])
    assert tab.current_method == method
    assert np.allclose(cut.frame()[1], normal / np.linalg.norm(normal))


def test_shaping_the_surface_does_not_lose_the_dragged_plane(tab):
    """A radius or a depth says nothing about where the plane sits (see above)."""
    select_method(tab, "spline")
    point, normal = (3.0, 2.0, 11.0), (0.6, 0.0, 0.8)
    tab.place_plane(point, normal)

    tab.method_sliders["spline"].slider.setValue(20)

    island = tab.current_cut()
    assert np.allclose(island.frame()[0], point)
    assert np.allclose(island.frame()[1], normal / np.linalg.norm(normal))


def test_a_flipped_dragged_plane_survives_a_change_of_method(tab):
    """Flip is about the side the plane takes, so the plane keeps being the input."""
    select_method(tab, "plane")
    point, normal = (3.0, 2.0, 11.0), (0.6, 0.0, 0.8)
    tab.place_plane(point, normal)

    tab.flip_side()
    select_method(tab, "spline")

    assert isinstance(tab.current_cut(), SplineCut)
    assert np.allclose(tab.current_cut().frame()[1],
                       -np.asarray(normal) / np.linalg.norm(normal))


def test_a_surface_that_misses_the_liver_has_nothing_to_draw(qapp, engine, tab):
    """An empty mesh is one PyVista refuses, and a raise here would stop the pane.

    The viewer's rebuild ends by switching its tools on; a surface with no
    points has to be reported as "nothing to show", not as an exception.
    """
    cut_surface = pytest.importorskip("src.gui.viewer.cut_surface")
    select_method(tab, "spline")

    # The organ of this case spans z 11-29 mm, so this island cannot touch it.
    tab.place_plane((0.0, 0.0, 1e4), (0.0, 0.0, 1.0))

    assert cut_surface.build_cut_surface(tab.current_cut(), engine.ct_volume,
                                         engine.liver_mask.voxel_data) is None


def test_the_liver_mesh_shows_what_the_volume_counts(qapp, engine):
    """A component in the mask is tissue in the numbers, so it is in the picture."""
    viewer_3d = pytest.importorskip("src.gui.viewer.viewer_3d")
    from src.core.stuctures import STRUCTURE_BY_KEY
    from src.resection_module.resection_volumetry import volume_cm3

    assert STRUCTURE_BY_KEY["liver"].keep_largest is False

    two_pieces = (box_mask(SHAPE, 2, 5, 3, 6, 4, 7)          # 4 x 4 x 4 voxels
                  | box_mask(SHAPE, 9, 10, 10, 11, 10, 11))   # and 2 x 2 x 2
    whole = viewer_3d.build_mask_mesh(engine.ct_volume, two_pieces)
    largest_only = viewer_3d.build_mask_mesh(engine.ct_volume, two_pieces,
                                             keep_largest=True)

    assert whole.n_points > largest_only.n_points
    assert volume_cm3(two_pieces, engine.ct_volume.spacing) == pytest.approx(
        72 * float(np.prod(engine.ct_volume.spacing)) / 1000.0)


# ------------------------------------------------------------------ the export
def test_the_accepted_plan_is_exportable_without_a_live_preview(tab, engine):
    """Confirming hands the panel the plan, which is what the button writes."""
    assert not tab.export_button.isEnabled()

    tab.place_plane(tuple(engine.liver_centre_mm), (0.0, 1.0, 0.0))
    engine.confirm(engine.plan(tab.current_cut()))
    tab.show_plan(engine.accepted_state())

    assert tab.export_button.isEnabled()


def test_the_export_prefers_the_preview_and_falls_back_to_the_plan(engine):
    """The choice MainWindow makes, without a render window to ask it."""
    from src.gui.main_window import plan_to_export

    plane = CuttingPlane(point=engine.liver_centre_mm, normal=(0.0, 1.0, 0.0))
    preview = engine.plan(plane)
    engine.confirm(preview)

    assert plan_to_export(preview, engine) is preview
    # `accepted_state` measures the plan afresh each time, so the question is
    # which plan it returns, not which object.
    written = plan_to_export(None, engine)
    assert written.confirmed
    assert written.cut_label == engine.accepted_state().cut_label
    assert plan_to_export(None, None) is None


# -------------------------------------- the plane is the Resection tab's to ask for
def test_a_new_case_has_not_been_asked_for_a_surface(tab):
    """§2A: a segmented liver is not yet a liver being cut.

    The tab used to answer `set_case` by describing a plane, and the window drew
    it, so the plane appeared across the organ while the user was still looking
    at the segmentation. Asking for a cut is now something the user does.
    """
    assert not tab.method_selected
    assert not tab.preview_button.isEnabled()
    assert not tab.hint_label.isHidden()
    assert "flat plane" in tab.hint_label.text().lower()
    assert "island" in tab.hint_label.text().lower()


def test_the_maths_do_not_wait_for_that_answer(tab, engine):
    """What is *chosen* only decides what is *drawn*: the cut is still describable."""
    assert isinstance(tab.current_cut(), CuttingPlane)
    assert tab.current_cut() == tab.current_plane()


def test_choosing_a_method_asks_for_the_plane(tab):
    select_method(tab, "plane")

    assert tab.method_selected
    assert tab.preview_button.isEnabled()
    assert tab.hint_label.isHidden()


def test_choosing_no_method_takes_the_ask_back(tab):
    select_method(tab, "spline")
    tab.method_combo.setCurrentIndex(0)

    assert not tab.method_selected
    assert not tab.preview_button.isEnabled()


@pytest.mark.parametrize("ask", [
    lambda tab: tab.position_slider.slider.setValue(3),
    lambda tab: tab.tilt_sliders["X"].slider.setValue(15),
    lambda tab: tab.axis_combo.setCurrentIndex(1),
    lambda tab: tab.place_plane((1.0, 2.0, 3.0), (0.0, 0.0, 1.0)),
    lambda tab: tab.set_centre((1.0, 2.0, 3.0)),
    pytest.param(lambda tab: tab.place_island(traced_loop(), (0, 0, 1)),
                 id="island traced in 3D"),
])
def test_moving_a_control_asks_for_the_plane_too(tab, ask):
    """A slider pulled, an orientation picked, a plane dropped in 3D, a loop
    drawn on the capsule: any of them is the user saying which surface they
    mean, whether or not the combo moved."""
    ask(tab)

    assert tab.method_selected
    assert tab.preview_button.isEnabled()


def test_a_new_liver_is_asked_again(tab, engine):
    select_method(tab, "plane")

    tab.set_case(engine)

    assert not tab.method_selected


class SceneLog:
    """The window's calls about the plane and the tools, recorded instead of rendered."""

    def __init__(self):
        self.surfaces = []
        self.tools = []
        self.methods = []
        self.cleared = 0

    def show_cut_surface(self, surface):
        self.surfaces.append(surface)

    def set_cut_tools_available(self, available):
        self.tools.append(bool(available))

    def set_method(self, method):
        self.methods.append(method)

    def clear_resection(self):
        self.cleared += 1


def planning_window(qapp, engine):
    """The window's planning wiring without the render window it would build."""
    from PySide6.QtWidgets import QTabWidget, QWidget
    from src.gui.main_window import MainWindow

    # `__new__` skips _build_ui: no VTK window, no GPU, the same methods.
    window = MainWindow.__new__(MainWindow)
    window.tabs = QTabWidget()
    for label in ("Data", "Segmentation", "Resection"):
        window.tabs.addTab(QWidget(), label)
    window._resection_page = window.tabs.count() - 1
    window.resection_tab = ResectionTab()
    window.resection_engine = engine
    window.resection_preview = None
    window.viewer = SceneLog()
    window._surface_mesh = lambda cut: f"mesh of {cut.label}"
    window.tabs.currentChanged.connect(window._on_tab_changed)
    window.resection_tab.cut_changed.connect(window.show_cutting_surface)
    window.resection_tab.set_case(engine)
    return window


def test_the_plane_is_not_drawn_while_another_tab_is_being_read(qapp, engine):
    window = planning_window(qapp, engine)
    select_method(window.resection_tab, "plane")

    window.show_cutting_surface(window.resection_tab.current_cut())

    assert window.viewer.surfaces, "the scene was asked about the plane"
    assert all(surface is None for surface in window.viewer.surfaces)


def test_opening_the_resection_tab_draws_it_and_off_again_removes_it(qapp, engine):
    window = planning_window(qapp, engine)
    select_method(window.resection_tab, "plane")
    window.tabs.setCurrentIndex(window._resection_page)

    assert window.viewer.surfaces[-1] == "mesh of Flat plane"
    assert window.viewer.tools[-1] is True

    window.tabs.setCurrentIndex(1)

    assert window.viewer.surfaces[-1] is None
    assert window.viewer.tools[-1] is False


def test_a_method_chosen_on_the_tab_shows_the_plane_at_once(qapp, engine):
    window = planning_window(qapp, engine)
    window.tabs.setCurrentIndex(window._resection_page)
    assert window.viewer.surfaces[-1] is None      # nothing asked for yet

    select_method(window.resection_tab, "plane")

    assert window.viewer.surfaces[-1] == "mesh of Flat plane"


def test_a_return_to_the_tab_shows_the_plane_the_controls_now_describe(qapp, engine):
    """The answer is drawn from the tab, not remembered from the last emission."""
    window = planning_window(qapp, engine)
    select_method(window.resection_tab, "spline")
    window.tabs.setCurrentIndex(window._resection_page)

    window.tabs.setCurrentIndex(0)
    window.tabs.setCurrentIndex(window._resection_page)

    assert window.viewer.surfaces[-1] == "mesh of Island"


def test_leaving_the_tab_leaves_the_halves_and_the_segmentation_alone(qapp, engine):
    window = planning_window(qapp, engine)
    select_method(window.resection_tab, "plane")
    window.tabs.setCurrentIndex(window._resection_page)
    clears = window.viewer.cleared      # a moved cut does replace the halves: earlier

    window.tabs.setCurrentIndex(1)

    assert window.viewer.cleared == clears, "only the plane is the tab's to hide"


def test_the_method_arms_only_its_tool_in_the_scene(qapp, engine):
    """Phase 3: the scene is told which method is live, whatever the fallback.

    The viewer gates its two tools by this answer - Drag plane for `plane`,
    Scissors for `spline`, neither while nothing is chosen - so it has to hear
    the combo's own data, not `current_method`, which would invent "plane".
    """
    window = planning_window(qapp, engine)
    window.tabs.setCurrentIndex(window._resection_page)

    select_method(window.resection_tab, "plane")
    assert window.viewer.methods[-1] == "plane"

    select_method(window.resection_tab, "spline")
    assert window.viewer.methods[-1] == "spline"

    window.resection_tab.method_combo.setCurrentIndex(0)    # "None yet"
    assert window.viewer.methods[-1] is None
