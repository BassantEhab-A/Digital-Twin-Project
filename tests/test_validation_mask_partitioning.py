"""A2 objective C - the two halves are a partition of the liver, always.

`partition_liver` takes the liver mask and a classification of the same voxels
and returns `liver & removed` and `liver & ~removed`. That is a partition by
construction - disjoint, together everything they came from - but only if the
voxels it looks at really are the same voxels, in the same place, every step of
a plan. So this file checks the four properties that make a partition, once for
each of the sixty sweep cuts, and then the properties that a construction alone
cannot guarantee: that the crop is pinned, that a second cut divides what the
first left rather than what the patient arrived with, and that nothing outside
the liver is ever claimed as tissue.

Subset, disjointness, union and complement are exact assertions throughout: a
voxel is a whole voxel, and there is no tolerance to argue about.
"""
import numpy as np
import pytest

from src.resection_module.cutting_plane import (
    CuttingPlane,
    liver_bounding_box,
    partition_liver,
)
from src.resection_module.geometry import grid_box, with_voxel_data
from src.resection_module.resection_geometry import (
    MultiPlaneCut,
    SplineCut,
)
from synthetic import box_mask, make_volume, two_blob_mask
import validation_cases as cases
import validation_reference as ref

SHAPE = cases.SHAPE
SPACING = cases.SPACING
VOXEL_MM3 = 3.0
BOX = grid_box(SHAPE)


def ct(direction=cases.FRAMES["identity"]):
    return make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING,
                       origin=cases.ORIGIN, direction=direction)


def masks_of(mask, direction=cases.FRAMES["identity"]) -> dict:
    """A liver plus a vessel that the fixed cuts are made to run through."""
    volume = ct(direction)
    return {
        "liver": with_voxel_data(volume, mask),
        "liver_vessels": with_voxel_data(volume, box_mask(SHAPE, 4, 5, 2, 5, 1, 4)),
    }


# ------------------------------------------------------------------- the sweep
@pytest.mark.parametrize(("method", "frame", "mask"), cases.case_ids())
def test_the_two_halves_are_a_partition_of_the_liver(method, frame, mask):
    """Subset, disjoint, union, complement - for every method and frame.

    Four properties, stated in voxels because a voxel is indivisible: neither
    half reaches outside the liver it was cut from, they share nothing, they
    together are all of it, and the count of the missing voxels is exactly
    zero. The result masks are also checked on the full case grid, because a
    half that came back cropped is a half measured from the wrong place.
    """
    case = cases.build(method, frame, mask)
    result = case.engine.plan(case.cut)
    liver = case.engine.liver_mask.voxel_data > 0
    resected = result.resected.voxel_data > 0
    remaining = result.remaining.voxel_data > 0

    assert resected.shape == liver.shape
    assert remaining.shape == liver.shape
    assert int(np.count_nonzero(resected & ~liver)) == 0
    assert int(np.count_nonzero(remaining & ~liver)) == 0
    assert int(np.count_nonzero(resected & remaining)) == 0
    assert np.array_equal(resected | remaining, liver)
    assert result.resected_voxels + result.remaining_voxels == int(liver.sum())
    assert result.partition_problems(liver) == []


@pytest.mark.parametrize(("method", "frame", "mask"), cases.case_ids())
def test_no_tissue_is_claimed_outside_the_organ(method, frame, mask):
    """The union is the liver, so nothing that was not liver is now specimen.

    A resampling or dilating step would add voxels around the mask's edge and
    the counts would still look reasonable; comparing the masks against the
    reference classification of the same cut is what shows the difference.
    """
    case = cases.build(method, frame, mask)
    result = case.engine.plan(case.cut)
    resected = result.resected.voxel_data > 0
    remaining = result.remaining.voxel_data > 0

    assert int(np.count_nonzero(resected | remaining)) == int(case.liver.sum())
    assert np.array_equal(resected | remaining, case.liver)
    apart = ref.disagreement(case.liver, case.reference, resected)
    assert apart["interior_voxels"] == 0
    assert apart["left_behind"] + apart["taken_as_well"] == apart["voxels"]


# ------------------------------------------------------- the construction itself
def test_the_partition_is_the_mask_and_the_classification():
    """The two halves are literally `liver & removed` and its complement.

    Checked on a spline island, whose `removes` is a polygon test rather than a
    distance: the identity has to hold voxel for voxel, including the columns
    the loop misses and the slices the sweep misses.
    """
    volume = ct()
    liver = box_mask(SHAPE, 0, 9, 0, 7, 0, 5) > 0
    u_axis, v_axis = ref.in_plane_axes((0, 0, 1))
    centre = np.asarray((6.5, 3.25, 15.0))
    points = [tuple(centre + 3.5 * np.cos(a) * u_axis + 3.0 * np.sin(a) * v_axis)
              for a in np.linspace(0.0, 2 * np.pi, 8, endpoint=False)]
    cut = SplineCut(normal=(0, 0, 1), control_points=points, sweep_mm=6.0)
    removed = cut.removes(volume, BOX)

    resected, remaining, box = partition_liver(volume, liver, cut)

    assert box == liver_bounding_box(liver)
    assert np.array_equal(resected, liver & removed)
    assert np.array_equal(remaining, liver & ~removed)
    assert int(np.count_nonzero(resected)) == 72
    assert int(np.count_nonzero(remaining)) == 480 - 72


def test_a_crop_pinned_by_the_first_cut_is_the_crop_the_second_uses():
    """Two accepted operations, one bounding box: the plan divides one region.

    The box is that of the whole liver, so the second cut sees the same voxels
    the first did. Left to itself it would measure from the box of what was
    left, and every distance in the plan would quietly change meaning.
    """
    engine = cases.engine_of("identity", "box")
    first = CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1))
    second = CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0))

    engine.confirm(engine.plan(first))
    whole_liver_box = engine.history.box
    step = engine.plan(second)
    engine.confirm(step)

    assert step.resected.voxel_data.shape == SHAPE
    assert engine.history.box == whole_liver_box
    assert np.array_equal(engine.history.original_liver,
                          box_mask(SHAPE, 0, 9, 0, 7, 0, 5) > 0)
    taken, left = engine.history.state_masks()
    assert np.array_equal(taken | left, engine.history.original_liver)
    assert int(np.count_nonzero(taken & left)) == 0
    # 288 by the first plane, then the 96 voxels of the wedge it had not taken.
    assert int(np.count_nonzero(taken)) == 352
    assert int(np.count_nonzero(left)) == 480 - 352


def test_a_second_cut_cannot_take_what_the_first_already_took():
    """The steps of a plan are disjoint, and their union is the specimen.

    The same wedge as above cut in the other order gives the same cumulative
    specimen - which is only true because each step is divided out of what the
    previous one left.
    """
    forward = cases.engine_of("identity", "box")
    first = CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1))
    second = CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0))
    forward.confirm(forward.plan(first))
    step = forward.plan(second)
    forward.confirm(step)
    step_mask = step.resected.voxel_data > 0
    taken, _ = forward.history.state_masks()

    backward = cases.engine_of("identity", "box")
    backward.confirm(backward.plan(second))
    backward.confirm(backward.plan(first))

    assert int(np.count_nonzero(step_mask & ~taken)) == 0
    assert int(np.count_nonzero(step_mask)) == 352 - 288
    assert np.array_equal(forward.history.remaining_mask(),
                          backward.history.remaining_mask())
    assert int(np.count_nonzero(taken)) == 352


def test_the_input_masks_are_never_what_the_plan_edits():
    """Every output is a new array; the case data comes back unchanged.

    The vessel mask is the one that would be damaged by a partition written in
    place, and it sits exactly where the wedge cuts, so it is checked rather
    than assumed.
    """
    mask = box_mask(SHAPE, 0, 9, 0, 7, 0, 5)
    before = {name: volume.voxel_data.copy()
              for name, volume in masks_of(mask).items()}
    engine = cases.engine_of("identity", "box")
    cut = MultiPlaneCut(planes=(CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1)),
                                CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0))))

    result = engine.plan(cut)
    engine.confirm(result)
    engine.plan(CuttingPlane(point=(0.0, 0.0, 20.0), normal=(0, 1, 0)))

    assert np.array_equal(engine.liver_mask.voxel_data, before["liver"])
    assert not np.shares_memory(result.resected.voxel_data,
                                engine.liver_mask.voxel_data)
    assert not np.shares_memory(result.remaining.voxel_data,
                                engine.liver_mask.voxel_data)


def test_a_surface_running_through_centres_leaves_the_ties_behind():
    """The tie convention is what makes a partition exact rather than sloppy.

    x = 6.5 mm runs through column i = 3 of this grid. Both halves are cut from
    the same mask with the same strict `> 0`, so the column can only be in the
    remnant - and the union of the two halves is the liver with nothing
    reported as both taken and left.
    """
    volume = ct()
    liver = np.ones(SHAPE, dtype=bool)
    plane = CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0))

    resected, remaining, _ = partition_liver(volume, liver, plane)

    assert int(np.count_nonzero(resected)) == 160
    assert int(np.count_nonzero(remaining)) == 320
    assert int(np.count_nonzero(remaining[:, :, 3])) == 80
    assert np.array_equal(resected | remaining, liver)
    assert int(np.count_nonzero(resected & remaining)) == 0


@pytest.mark.parametrize("mask_name, expected_voxels", (("box", 480), ("l", 432),
                                                        ("two", 120)))
def test_a_disconnected_or_concave_liver_still_partitions_exactly(mask_name,
                                                                  expected_voxels):
    """The masks the sweep uses, at the level of the masks themselves.

    432 = 480 voxels less a 4 x 4 x 3 notch, and 120 = two 5 x 4 x 3 boxes that
    never touch: in both shapes the two halves reconstruct the liver exactly,
    which a component policy or a meshing step would quietly fail to do.
    """
    mask = cases.MASKS[mask_name][0]
    assert int(np.count_nonzero(mask)) == expected_voxels == cases.MASKS[mask_name][1]

    engine = cases.engine_of("identity", mask_name)
    result = engine.plan(CuttingPlane(point=(6.0, 0.0, 0.0), normal=(1, 0, 0)))
    liver = mask > 0
    resected = result.resected.voxel_data > 0
    remaining = result.remaining.voxel_data > 0

    assert np.array_equal(resected | remaining, liver)
    assert int(np.count_nonzero(resected & remaining)) == 0
    assert int(np.count_nonzero(resected & ~liver)) == 0
    assert result.measurements["resected_cm3"] + result.measurements[
        "remaining_cm3"] == pytest.approx(expected_voxels * VOXEL_MM3 / 1000.0)


def test_a_cut_of_a_disconnected_liver_divides_each_piece_on_its_own_terms():
    """Two blobs, one sagittal plane: a partition is a partition at any shape.

    The blobs occupy x = 3.5-5.5 mm and x = 6.5-8.5 mm, so the plane at
    x = 5.0 mm takes the far column of the near blob (5 x 4 x 1 = 20 voxels)
    and the whole of the far one (5 x 4 x 3 = 60). Neither half reaches into
    the other blob, and the two together are still exactly the 120 voxels the
    mask was made of.
    """
    mask = two_blob_mask(SHAPE, (0, 4, 0, 3, 0, 2), (5, 9, 4, 7, 3, 5)) > 0
    near, far = mask.copy(), mask.copy()
    near[5:] = False       # the blobs are also separated along z
    far[:5] = False
    engine = cases.engine_of("identity", "two")
    plane = CuttingPlane(point=(5.0, 0.0, 0.0), normal=(1, 0, 0))
    result = engine.plan(plane)
    resected = result.resected.voxel_data > 0
    remaining = result.remaining.voxel_data > 0

    assert int(np.count_nonzero(near)) == int(np.count_nonzero(far)) == 60
    assert int(np.count_nonzero(resected & near)) == 20
    assert int(np.count_nonzero(resected & far)) == 60
    assert int(np.count_nonzero(remaining & near)) == 40
    assert int(np.count_nonzero(remaining & far)) == 0
    assert np.array_equal(resected | remaining, mask)
    assert int(np.count_nonzero(resected & remaining)) == 0
    # Nothing here lies on the surface - the closest voxel centre is 0.5 mm off
    # it - so this time the engine and the reference have no excuse to differ.
    grid = ref.Grid(SHAPE, SPACING, cases.ORIGIN, cases.FRAMES["identity"])
    assert np.min(np.abs(ref.plane_distance(grid, (5.0, 0.0, 0.0), (1, 0, 0))[mask])) \
        == 0.5
    assert np.array_equal(resected, mask & ref.plane_removed(
        grid, (5.0, 0.0, 0.0), (1, 0, 0)))
    assert result.measurements["resected_cm3"] == pytest.approx(80 * VOXEL_MM3 / 1000)
    assert result.measurements["remaining_cm3"] == pytest.approx(40 * VOXEL_MM3 / 1000)
