"""Scissors traces: from clicks to an island, measured against what was drawn.

A loop of clicks becomes an island that goes through the organ. These tests
hold it to three things: the geometry is the one that was drawn, it is measured
in patient millimetres whatever the grid looks like, and a gesture that does
not imply a cut is refused with the reason.

`SplineCut`'s own spline and polygon maths are already tested in
test_cutting_surfaces.py, so the measurements here are taken from `cut.removes`
and compared against what was drawn in millimetres.
"""
import numpy as np
import pytest

from src.resection_module.freehand import (
    MIN_TRACE_POINTS,
    cut_from_trace,
    deduplicate,
    loop_area_mm2,
    through_liver_sweep,
    view_direction,
)
from src.resection_module.geometry import grid_box
from src.resection_module.resection_geometry import SplineCut
from synthetic import box_mask, make_volume

SHAPE = (16, 20, 20)                # (Z, Y, X)
SPACING = (1.0, 1.5, 2.0)           # (X, Y, Z), deliberately not cubes
ORIGIN = (0.0, -4.0, 6.0)
LIVER_BOX = (2, 13, 3, 16, 4, 15)   # (z0, z1, y0, y1, x0, x1), inclusive

UP = (0, 0, 1)                      # looking down: the trace is on the top capsule
X_LOW, X_HIGH = 5.2, 16.2           # the traced square, off the grid ties on purpose
Y_LOW, Y_HIGH = 3.3, 14.2
TRACE_Z = 24.0
TRACED_MM2 = (X_HIGH - X_LOW) * (Y_HIGH - Y_LOW)
CIRCLE_R = 6.0                      # a hand traces a lesion, not a rectangle
CIRCLE_MM2 = float(np.pi * CIRCLE_R ** 2)


def liver():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING,
                     origin=ORIGIN)
    return ct, box_mask(SHAPE, *LIVER_BOX)


def patient_centres(volume):
    """Patient mm of every voxel centre, shaped (Z, Y, X, 3)."""
    z, y, x = np.indices(SHAPE)
    corners = np.stack([x + 0.5, y + 0.5, z + 0.5], axis=-1).reshape(-1, 3)
    return volume.voxel_to_patient(corners).reshape(*SHAPE, 3)


def square(z=TRACE_Z):
    """A loop drawn at height `z` on the capsule, in patient mm."""
    return [(X_LOW, Y_LOW, z), (X_HIGH, Y_LOW, z),
            (X_HIGH, Y_HIGH, z), (X_LOW, Y_HIGH, z)]


def circle(x=10.0, y=9.0, z=TRACE_Z, axis="z", clicks=12):
    """The clicks a hand makes going once around a lesion, in patient mm."""
    angles = np.linspace(0.0, 2 * np.pi, clicks, endpoint=False)
    offsets = CIRCLE_R * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    if axis == "z":
        return [(x + du, y + dv, z) for du, dv in offsets]
    return [(x, y + du, z + dv) for du, dv in offsets]


def spline_area_mm2(cut):
    """The area of the smoothed loop, measured off the polygon the cut builds."""
    loop = cut.loop_uv()
    u, v = loop[:, 0], loop[:, 1]
    return float(abs(0.5 * np.sum(u * np.roll(v, -1) - np.roll(u, -1) * v)))


def footprint(cut, ct, liver_mask):
    """(removed, columns, liver voxels under those columns, array axis of the view).

    A traced island is a prism along the viewing direction, so `removed` against
    `through` says the one thing that matters: the prism left the organ instead
    of stopping inside it.
    """
    removed = cut.removes(ct, grid_box(SHAPE)) & (liver_mask > 0)
    axis = 2 - int(np.argmax(np.abs(cut.normal)))   # patient x,y,z -> array z,y,x
    columns = removed.any(axis=axis)
    return removed, columns, reached(columns, axis) & (liver_mask > 0), axis


def reached(columns, axis):
    """A (Z, Y, X) prism from the 2D footprint the camera looks through."""
    shape = list(SHAPE)
    shape[axis] = 1
    return np.broadcast_to(columns.reshape(shape), SHAPE)


# ---------------------------------------------------------------- the direction
def test_view_direction_points_where_the_camera_looks():
    assert np.allclose(view_direction((0, 0, -10), (0, 0, 3)), (0, 0, 1))
    assert np.linalg.norm(view_direction((5, 0, 0), (0, 0, 0))) == pytest.approx(1.0)


def test_a_camera_on_its_focal_point_has_no_direction():
    with pytest.raises(ValueError, match="focal point"):
        view_direction((1, 2, 3), (1, 2, 3))


# -------------------------------------------------------------------- the clicks
def test_clicks_on_top_of_each_other_are_one_click():
    trace = [(0, 0, 0), (0.5, 0.4, 0), (10, 0, 0), (10.2, 0, 0), (10, 10, 0)]

    assert np.array_equal(deduplicate(trace), [(0, 0, 0), (10, 0, 0), (10, 10, 0)])


def test_a_trace_that_ends_where_it_started_is_already_closed():
    assert len(deduplicate(square() + [square()[0]])) == 4


# ---------------------------------------------------------------------- the area
def test_the_area_is_the_traced_square_whichever_way_it_is_seen():
    for normal in (UP, (0, 0, -1)):
        assert loop_area_mm2(square(z=0.0), normal) == pytest.approx(TRACED_MM2)


def test_a_loop_seen_edge_on_encloses_nothing():
    """Viewing along X, a square drawn on the top capsule is a line."""
    assert loop_area_mm2(square(), (1, 0, 0)) == pytest.approx(0.0, abs=1e-9)


def test_a_figure_of_eight_encloses_almost_nothing():
    bowtie = [(0, 0, 0), (10, 10, 0), (10, 0, 0), (0, 10, 0)]

    assert loop_area_mm2(bowtie, UP) == pytest.approx(0.0, abs=1e-9)


# ----------------------------------------------------------------- the sweep
def test_the_sweep_reaches_across_the_liver_plus_padding():
    ct, liver_mask = liver()

    # The liver spans z indices 2..13, so (13 + 1 - 2) voxels of SPACING[2] mm.
    assert through_liver_sweep(ct, liver_mask, UP, padding_mm=10.0) == pytest.approx(
        (LIVER_BOX[1] + 1 - LIVER_BOX[0]) * SPACING[2] + 20.0)


def test_an_oblique_normal_measures_the_diagonal_not_a_side():
    ct, liver_mask = liver()

    assert through_liver_sweep(ct, liver_mask, (1, 1, 1)) > \
        through_liver_sweep(ct, liver_mask, UP)


# ------------------------------------------------------------- the cut it builds
def test_a_traced_circle_becomes_an_island_of_the_same_size():
    ct, liver_mask = liver()

    cut = cut_from_trace(circle(), UP, ct, liver_mask)

    assert isinstance(cut, SplineCut)
    assert np.allclose(cut.normal, UP)
    assert spline_area_mm2(cut) == pytest.approx(CIRCLE_MM2, rel=0.1)


def test_the_island_stays_where_it_was_traced():
    """Nothing far from the clicks may be taken - the sweep is depth, not width."""
    ct, liver_mask = liver()

    cut = cut_from_trace(circle(), UP, ct, liver_mask)

    removed, *_ = footprint(cut, ct, liver_mask)
    centres = patient_centres(ct)
    from_centre = np.hypot(centres[..., 0][removed] - 10.0,
                           centres[..., 1][removed] - 9.0)

    assert removed.any()
    assert from_centre.max() <= CIRCLE_R + 1.5     # one voxel's diagonal of slop


def test_the_island_goes_through_the_organ_and_not_only_into_it():
    """The clicks are on the capsule; the cut has to come out of the far side."""
    ct, liver_mask = liver()

    cut = cut_from_trace(circle(), UP, ct, liver_mask)

    removed, columns, through, _ = footprint(cut, ct, liver_mask)

    assert columns.any()
    # Every liver voxel under the loop is taken, top of the organ to bottom.
    assert np.array_equal(removed, through)
    # ... including the bottom of the liver, well below the traced height.
    assert removed[LIVER_BOX[0]].any() and removed[LIVER_BOX[1]].any()


def test_a_wobbly_trace_still_bounds_a_straight_island():
    """Clicks at varying heights are projected: the loop is planar by design."""
    ct, liver_mask = liver()
    wobbly = [(p[0], p[1], p[2] + w) for p, w in
              zip(circle(clicks=8), (-1.5, 2.0, 0.5, -2.5, 1.0, 2.5, -1.0, 0.0))]
    level_z = float(np.mean([p[2] for p in wobbly]))
    flat = [(p[0], p[1], level_z) for p in wobbly]

    traced = cut_from_trace(wobbly, UP, ct, liver_mask).removes(ct, grid_box(SHAPE))
    level = cut_from_trace(flat, UP, ct, liver_mask).removes(ct, grid_box(SHAPE))

    assert np.array_equal(traced, level)
    assert traced.any()


def test_the_island_follows_the_view_and_not_the_axes():
    """Turn the camera to look along X and the same clicks cut a side window."""
    ct, liver_mask = liver()

    side = cut_from_trace(circle(x=10.0, y=9.0, z=22.0, axis="x"), (1, 0, 0),
                          ct, liver_mask)

    removed, columns, through, axis = footprint(side, ct, liver_mask)
    top_down = cut_from_trace(circle(), UP, ct, liver_mask).removes(ct, grid_box(SHAPE))

    assert axis == 2 and columns.shape == (SHAPE[0], SHAPE[1])
    # A prism along X: the whole liver depth of every column inside the loop.
    assert np.array_equal(removed, through)
    # And it is not the top-down island: the camera, not the grid, set the plane.
    assert not np.array_equal(removed, top_down)


# ------------------------------------------------------------------ refusals
def test_two_clicks_are_not_an_island():
    ct, liver_mask = liver()

    with pytest.raises(ValueError, match=str(MIN_TRACE_POINTS)):
        cut_from_trace(square()[:2], UP, ct, liver_mask)


def test_a_line_drawn_across_the_liver_is_refused():
    """Three clicks well apart but almost collinear: a scratch, not a loop."""
    ct, liver_mask = liver()

    with pytest.raises(ValueError, match="not a line"):
        cut_from_trace([(X_LOW, Y_LOW, TRACE_Z), (X_HIGH, Y_LOW, TRACE_Z),
                        (10.7, Y_LOW + 2.5, TRACE_Z)], UP, ct, liver_mask)


def test_a_tiny_loop_is_refused_before_it_becomes_a_cut():
    ct, liver_mask = liver()

    with pytest.raises(ValueError, match="mm"):
        cut_from_trace([(5.2, 3.3, TRACE_Z), (8.2, 3.3, TRACE_Z),
                        (6.7, 6.0, TRACE_Z)], UP, ct, liver_mask)


def test_the_minimum_is_a_policy_the_caller_can_overrule():
    ct, liver_mask = liver()

    cut = cut_from_trace([(5.2, 3.3, TRACE_Z), (8.2, 3.3, TRACE_Z),
                          (6.7, 6.0, TRACE_Z)], UP, ct, liver_mask, min_area_mm2=1.0)

    assert isinstance(cut, SplineCut)
