"""A plan is a list of accepted cuts, not a mask that got edited.

These tests hold the history to what the design asks for (§2.3, §7.2, §12):
the original liver never changes, each accepted cut divides what the previous
ones left, undo/redo/reset move the plan without moving the data, the halves of
the whole plan still partition the liver, and a written plan rebuilds to the
same voxels.

The volumes and percentages are checked against `validation_reference` - the
float64 grid and the textbook plane equation - rather than against another
number the same engine reported, because a plan's arithmetic is exactly the
place where agreeing with itself proves nothing.
"""
import numpy as np
import pytest

from src.resection_module.cutting_plane import CuttingPlane
from src.resection_module.geometry import place_in_bbox, with_voxel_data
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_history import ResectionHistory
from synthetic import box_mask, make_volume
import validation_reference as ref

SHAPE = (14, 16, 16)
SPACING = (1.0, 1.5, 2.0)
ORIGIN = (0.0, -4.0, 6.0)
LIVER_BOX = (2, 11, 3, 12, 4, 13)
IDENTITY = (1, 0, 0, 0, 1, 0, 0, 0, 1)

# The liver above spans x 4.5-13.5, y 1.25-14.75, z 11-29 mm, so each of these
# takes a corner of it and neither takes all of it.
SLICE_OFF_THE_TOP = CuttingPlane(point=(0.0, 0.0, 20.0), normal=(0.0, 0.0, 1.0))
SLICE_OFF_THE_RIGHT = CuttingPlane(point=(9.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0))


def engine_with_liver():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING,
                     origin=ORIGIN)
    masks = {"liver": with_voxel_data(ct, box_mask(SHAPE, *LIVER_BOX))}
    return ResectionEngine(ct, masks)


def history_of(cuts):
    engine = engine_with_liver()
    for cut in cuts:
        engine.confirm(engine.plan(cut))
    return engine, engine.history


def reference_plan(cuts):
    """The grid, the liver, and what the reference says survives these cuts.

    Each cut keeps the voxels on the negative side of its own plane, which is
    the convention the engine documents - an on-surface voxel is left behind -
    and is recomputed here in float64 from the plane equation, voxel centre by
    voxel centre.
    """
    grid = ref.Grid(SHAPE, SPACING, ORIGIN, IDENTITY)
    liver = box_mask(SHAPE, *LIVER_BOX) > 0
    left = liver.copy()
    for cut in cuts:
        left = left & ~ref.plane_removed(grid, cut.point, cut.normal)
    return grid, liver, left


# ----------------------------------------------------------------------- the list
def test_an_empty_history_leaves_the_whole_liver_to_cut():
    engine = engine_with_liver()
    liver = engine.liver_mask.voxel_data > 0

    assert engine.history.count == 0
    assert not engine.history.can_undo
    assert np.array_equal(engine.history.remaining_mask(), liver)
    assert engine.accepted_state() is None
    assert engine.confirmed_result is None


def test_undo_and_redo_answer_when_there_is_nothing_to_do():
    engine = engine_with_liver()

    assert engine.undo() is None
    assert engine.redo() is None

    engine.confirm(engine.plan(SLICE_OFF_THE_TOP))

    assert engine.undo() is not None
    assert engine.history.count == 0
    assert engine.redo() is not None
    assert engine.history.count == 1
    assert engine.undo() is not None
    assert engine.history.count == 0, "stepping back is repeatable, not one-shot"


def test_accepting_after_an_undo_ends_the_undone_branch():
    """Redoing a cut the plan has moved past would re-cut tissue that is gone."""
    engine = engine_with_liver()
    engine.confirm(engine.plan(SLICE_OFF_THE_TOP))

    engine.undo()
    engine.confirm(engine.plan(SLICE_OFF_THE_RIGHT))

    assert not engine.history.can_redo
    assert engine.history.cuts == (SLICE_OFF_THE_RIGHT,)


# --------------------------------------------------------------- the derived liver
def test_a_second_cut_divides_only_what_the_first_left():
    engine, history = history_of([SLICE_OFF_THE_TOP])
    after_first = history.remaining_mask().copy()
    second_removes = place_in_bbox(
        SLICE_OFF_THE_RIGHT.removes(engine.ct_volume, history.box).astype(np.uint8),
        history.box, SHAPE) > 0

    second = engine.plan(SLICE_OFF_THE_RIGHT)

    step = second.resected.voxel_data > 0
    grid, liver, left_by_reference = reference_plan([SLICE_OFF_THE_TOP])

    assert np.array_equal(step, after_first & second_removes)
    assert not np.any(step & ~after_first), "a piece already taken cannot be taken again"
    # The remnant of the first cut, described without the engine: the liver's
    # five slices below z = 20 mm, 10 x 10 voxels each, so the tissue the
    # second cut starts from is 10 mm of x by 15 mm of y by 10 mm of z.
    assert np.array_equal(after_first, left_by_reference)
    assert int(np.count_nonzero(liver)) == 1000
    assert int(np.count_nonzero(left_by_reference)) == 500
    assert second.measurements["total_liver_cm3"] == pytest.approx(
        grid.volume_cm3(left_by_reference))
    assert second.measurements["total_liver_cm3"] == pytest.approx(
        10.0 * 15.0 * 10.0 / 1000.0)
    assert second.measurements["resected_cm3"] + second.measurements[
        "remaining_cm3"] == pytest.approx(grid.volume_cm3(left_by_reference))


def test_the_plan_numbers_are_cumulative_and_the_step_numbers_are_not():
    engine, history = history_of([SLICE_OFF_THE_TOP])
    taken_first = int(np.count_nonzero(history.removed_crop()))

    second = engine.plan(SLICE_OFF_THE_RIGHT)

    spacing_mm3 = np.prod(SPACING) / 1000.0
    assert second.measurements["resected_cm3"] == pytest.approx(
        (second.resected_voxels) * spacing_mm3)
    assert second.measurements["plan_resected_cm3"] == pytest.approx(
        (taken_first + second.resected_voxels) * spacing_mm3)
    assert second.measurements["accepted_operations"] == 1
    assert second.measurements["plan_resected_cm3"] > second.measurements["resected_cm3"]


def test_the_whole_plan_still_partitions_the_original_liver():
    _, history = history_of([SLICE_OFF_THE_TOP, SLICE_OFF_THE_RIGHT])
    liver = history.original_liver
    taken, left = history.state_masks()

    assert np.count_nonzero(taken & left) == 0
    assert np.array_equal(taken | left, liver)
    assert history.remaining_mask().shape == SHAPE


def test_reset_returns_to_the_original_liver():
    engine, history = history_of([SLICE_OFF_THE_TOP, SLICE_OFF_THE_RIGHT])

    engine.cancel()

    assert history.count == 0
    assert engine.accepted_state() is None
    assert np.array_equal(history.remaining_mask(), history.original_liver)


def test_undo_undoes_exactly_one_operation():
    engine, history = history_of([SLICE_OFF_THE_TOP, SLICE_OFF_THE_RIGHT])[:2]
    after_both = history.remaining_mask().copy()
    after_first = history_of([SLICE_OFF_THE_TOP])[1].remaining_mask()

    engine.undo()

    assert history.count == 1
    assert np.array_equal(history.remaining_mask(), after_first)
    assert not np.array_equal(after_both, after_first)

    engine.redo()
    assert np.array_equal(history.remaining_mask(), after_both)


def test_previewing_changes_nothing_about_the_plan():
    """A preview is a question. Cancelling it, which the GUI does by dropping it,
    cannot leave the accepted plan different from how it started."""
    engine, history = history_of([SLICE_OFF_THE_TOP])
    before = history.remaining_mask().copy()

    engine.plan(SLICE_OFF_THE_RIGHT)
    engine.plan(SLICE_OFF_THE_TOP.translated(-4.0))

    assert history.count == 1
    assert np.array_equal(history.remaining_mask(), before)


def test_no_operation_ever_writes_on_the_original_mask():
    engine = engine_with_liver()
    liver_before = engine.liver_mask.voxel_data.copy()

    for cut in (SLICE_OFF_THE_TOP, SLICE_OFF_THE_RIGHT):
        engine.confirm(engine.plan(cut, margin_mm=5.0))
    engine.undo()
    engine.plan(SLICE_OFF_THE_TOP)

    assert np.array_equal(engine.liver_mask.voxel_data, liver_before)


def test_a_measured_plan_reports_no_conservation_problem():
    engine, _ = history_of([SLICE_OFF_THE_TOP])
    grid, liver, left_by_reference = reference_plan([SLICE_OFF_THE_TOP])

    state = engine.accepted_state()
    preview = engine.plan(SLICE_OFF_THE_RIGHT)

    # One accepted cut leaves the same remnant measured two ways, so the two
    # percentages agreeing would prove nothing. What they both have to equal is
    # the reference count: 500 voxels of the 1000 the liver was made of.
    assert np.array_equal(state.remaining.voxel_data > 0, left_by_reference)
    assert state.measurements["flr_percent"] == pytest.approx(50.0)
    assert state.measurements["plan_flr_percent"] == pytest.approx(
        100.0 * int(np.count_nonzero(left_by_reference))
        / int(np.count_nonzero(liver)))
    assert state.measurements["plan_resected_cm3"] == pytest.approx(
        grid.volume_cm3(liver & ~left_by_reference))
    assert not any("not conserved" in warning for warning in state.warnings)
    assert not any("does not account" in warning for warning in preview.warnings)


# ------------------------------------------------------------- writing it down
def test_a_plan_rebuilds_from_the_numbers_it_reports():
    engine, history = history_of([SLICE_OFF_THE_TOP, SLICE_OFF_THE_RIGHT])
    parameters = history.parameters()

    rebuilt = ResectionHistory.from_parameters(
        engine.ct_volume, engine.liver_mask.voxel_data, parameters)

    assert rebuilt.count == 2
    assert np.array_equal(rebuilt.remaining_mask(), history.remaining_mask())
    assert rebuilt.parameters() == parameters


def test_a_history_needs_a_liver_to_hold():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16))

    with pytest.raises(ValueError, match="empty"):
        ResectionHistory(ct, np.zeros(SHAPE, dtype=np.uint8))
