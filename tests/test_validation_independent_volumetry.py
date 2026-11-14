"""A2 objective D - the volumes, counted by someone who is not the engine.

Volumetry is three arithmetic steps: count the voxels, multiply by the volume
one voxel occupies, divide by 1000. Every one of them is small enough to be
done three ways at once, and that is what this file does:

* the engine, which counts its own classification and multiplies by
  `np.prod(spacing)` (`src.resection_module.resection_volumetry`);
* `validation_reference`, which counts a classification built on a dense
  float64 grid and multiplies by the determinant of the three voxel axes;
* the Insight Toolkit, which is asked for the radius of the sphere holding the
  same volume and has no idea the resection module exists.

Three implementations that agree say something; the engine agreeing with itself
says nothing at all. Alongside those, some numbers that need no implementation
at all - a cuboid's volume from its millimetre dimensions, a percentage from
two hand-counted voxel totals - because a validation phase is when a figure
should be checkable with a ruler and a calculator.

This is mathematical validation. What the numbers mean clinically - whether a
40 % future liver remnant is safe for a given patient - is outside every one of
these tests.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import SimpleITK as sitk

from src.resection_module.cutting_plane import CuttingPlane
from src.resection_module.geometry import with_voxel_data
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_volumetry import conservation_problems
from synthetic import box_mask, make_volume
import validation_cases as cases
import validation_reference as ref

SHAPE = cases.SHAPE
SPACING = cases.SPACING
ORIGIN = cases.ORIGIN

# 1.0 x 1.5 x 2.0 mm. Every volume in this file is a whole multiple of it, so
# a mismatch is a whole voxel and never a rounding argument.
VOXEL_MM3 = 3.0
LIVER_VOXELS = 480
LIVER_CM3 = LIVER_VOXELS * VOXEL_MM3 / 1000.0        # 1.44 cm3

# The 10 x 10 x 10 voxel liver the plan tests use, on spacing (1, 1.5, 2).
CUBOID_SHAPE = (14, 16, 16)
CUBOID_SPACING = (1.0, 1.5, 2.0)
CUBOID_ORIGIN = (0.0, -4.0, 6.0)
CUBOID_BOX = (2, 11, 3, 12, 4, 13)
# ... which is 10 mm of x, 15 mm of y and 20 mm of z of tissue: 3 cm3 measured
# with a ruler, before anybody counted a voxel.
CUBOID_CM3 = 10.0 * 15.0 * 20.0 / 1000.0


def itk_volume_cm3(mask, spacing_xyz) -> float:
    """The volume ITK measures for one label, in cm3.

    `LabelShapeStatisticsImageFilter` reports its result as the radius of the
    sphere of equal volume, so the answer is turned back into millimetres
    cubed. Spacing is reversed on the way in because the image is (X, Y, Z)
    and the array is (Z, Y, X) - the one convention this whole project keeps
    tripping over, and a reason to state it here rather than assume it.
    """
    mask = np.asarray(mask) > 0
    if not mask.any():
        return 0.0

    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.SetSpacing(tuple(float(value) for value in reversed(spacing_xyz)))
    statistics = sitk.LabelShapeStatisticsImageFilter()
    statistics.Execute(image)
    return ref.volume_from_equivalent_sphere_mm3(
        statistics.GetEquivalentSphericalRadius(1)) / 1000.0


def cuboid_engine():
    ct = make_volume(np.zeros(CUBOID_SHAPE, dtype=np.int16),
                     spacing=CUBOID_SPACING, origin=CUBOID_ORIGIN)
    liver = box_mask(CUBOID_SHAPE, *CUBOID_BOX)
    return ResectionEngine(ct, {"liver": with_voxel_data(ct, liver)}), liver


def case_volume(mask) -> float:
    """The reference's own answer: voxels, times 3 mm3, over 1000."""
    return int(np.count_nonzero(mask)) * VOXEL_MM3 / 1000.0


def volume_of(shape, spacing, mask) -> float:
    """What the engine calls the total liver of one grid, in cm3."""
    ct = make_volume(np.zeros(shape, dtype=np.int16), spacing=spacing,
                     origin=(0.0, 0.0, 0.0))
    engine = ResectionEngine(ct, {"liver": with_voxel_data(ct, mask)})
    return engine.plan(CuttingPlane(point=(0.0, 0.0, 1e4),
                                    normal=(0, 0, 1))).measurements[
        "total_liver_cm3"]


# --------------------------------------------------------------- the voxel volume
@pytest.mark.parametrize("frame", sorted(cases.FRAMES))
def test_the_voxel_volume_is_the_jacobian_of_the_three_voxel_axes(frame):
    """|det (D . diag(spacing))| is the volume one voxel index step claims.

    Rotation matrices have determinant 1 and mirrors -1, so the volume cannot
    depend on the frame - and the engine, which multiplies the spacings and
    ignores the direction matrix entirely, is right to. The reference takes the
    determinant instead of the product, which is the same answer by a different
    route and the one that would notice a sheared voxel.
    """
    direction = cases.FRAMES[frame]
    measurement = cases.engine_of(frame, "box").plan(
        CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1))).measurements

    assert measurement["voxel_mm3"] == pytest.approx(
        ref.voxel_jacobian_mm3(SPACING, direction), rel=1e-12)
    assert measurement["voxel_mm3"] == pytest.approx(math.prod(SPACING))
    assert measurement["voxel_mm3"] == VOXEL_MM3


def test_a_cuboid_liver_measures_the_same_by_ruler_reference_and_itk():
    """Three routes to one liver's volume, and a ruler among them.

    The box spans voxel indices 2-11 in z, 3-12 in y, 4-13 in x, so it is 10
    slices, 10 rows and 10 columns of (1, 1.5, 2) mm voxels: 20 mm x 15 mm x
    10 mm. The reference gets the same figure by adding half a voxel to each
    end of the span of the voxel centres it built, which is a fourth route
    because it never counts a voxel at all.
    """
    engine, liver = cuboid_engine()
    grid = ref.Grid(CUBOID_SHAPE, CUBOID_SPACING, CUBOID_ORIGIN,
                    (1, 0, 0, 0, 1, 0, 0, 0, 1))
    centres = grid.centres_mm()[liver > 0]
    extents = [centres[:, axis].max() - centres[:, axis].min()
               + CUBOID_SPACING[axis] for axis in range(3)]

    measurement = engine.plan(CuttingPlane(point=(0.0, 0.0, 20.0),
                                           normal=(0, 0, 1))).measurements

    assert extents == pytest.approx([10.0, 15.0, 20.0])
    assert math.prod(extents) / 1000.0 == pytest.approx(CUBOID_CM3)
    assert grid.volume_cm3(liver) == pytest.approx(CUBOID_CM3)
    assert itk_volume_cm3(liver, CUBOID_SPACING) == pytest.approx(
        CUBOID_CM3, rel=1e-9)
    assert measurement["total_liver_cm3"] == pytest.approx(CUBOID_CM3)
    assert int(np.count_nonzero(liver)) == 1000


@pytest.mark.parametrize(("method", "frame", "mask"), cases.case_ids())
def test_itk_counts_what_the_engine_says_it_cut(method, frame, mask):
    """The engine's own masks, recounted by a library that never heard of it.

    This is the volumetry step on its own: the masks are the ones the engine
    produced, so a disagreement here can only be in the counting or the
    multiplying, not in where the surface was.
    """
    case = cases.build(method, frame, mask)
    result = case.engine.plan(case.cut)
    resected = result.resected.voxel_data > 0
    remaining = result.remaining.voxel_data > 0

    assert result.measurements["resected_cm3"] == pytest.approx(
        itk_volume_cm3(resected, SPACING), rel=1e-9)
    assert result.measurements["remaining_cm3"] == pytest.approx(
        itk_volume_cm3(remaining, SPACING), rel=1e-9)
    assert result.measurements["total_liver_cm3"] == pytest.approx(
        itk_volume_cm3(resected | remaining, SPACING), rel=1e-9)


@pytest.mark.parametrize(("method", "frame", "mask"), cases.case_ids())
def test_the_reference_volume_of_a_cut_is_the_engine_volume(method, frame, mask):
    """The same volumes from the reference classification, with ITK in the middle.

    One licence is taken, and it is the one the whole sweep has to take: a voxel
    whose centre lies exactly on the surface belongs to whichever side a
    float32 round-off puts it on, so the two answers may differ by that many
    voxels and no more. With 10 x 8 x 6 voxels of 3 mm3, the widest the sweep
    ever needs is one voxel, or 0.003 cm3.
    """
    case = cases.build(method, frame, mask)
    result = case.engine.plan(case.cut)
    apart = ref.disagreement(case.liver, case.reference,
                             result.resected.voxel_data > 0)
    allowed_cm3 = apart["voxels"] * VOXEL_MM3 / 1000.0
    expected_resected = case.grid.volume_cm3(case.liver & case.reference)
    expected_remaining = case.grid.volume_cm3(case.liver & ~case.reference)

    assert result.measurements["resected_cm3"] == pytest.approx(
        expected_resected, abs=allowed_cm3 + 1e-12)
    assert result.measurements["remaining_cm3"] == pytest.approx(
        expected_remaining, abs=allowed_cm3 + 1e-12)
    assert expected_resected + expected_remaining == pytest.approx(
        case.grid.volume_cm3(case.liver), abs=allowed_cm3 + 1e-12)
    assert itk_volume_cm3(case.liver & case.reference, SPACING) == pytest.approx(
        expected_resected, rel=1e-9)


# ------------------------------------------------------------------ percentages
@pytest.mark.parametrize(("mask", "taken", "left"), [
    ("box", 288, 192),     # 6 of 10 slices along z
    ("l", 240, 192),       # the same slices, minus a 4 x 4 x 3 notch
    ("two", 72, 48),       # both blobs lose their upper three z slices
])
def test_a_percentage_is_a_share_of_the_organ_the_patient_arrived_with(mask,
                                                                      taken,
                                                                      left):
    """FLR is remnant over original liver, counted by hand.

    The plane is z = 13 mm with normals pointing up; the voxel centres run 6,
    8, ... 24 mm, so six of them are above it. Both counts and both percentages
    are written from those numbers, and neither is read back from the engine.
    """
    engine = cases.engine_of("identity", mask)
    result = engine.plan(CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1)))
    total = taken + left

    assert int(np.count_nonzero(result.resected.voxel_data)) == taken
    assert int(np.count_nonzero(result.remaining.voxel_data)) == left
    assert result.measurements["total_liver_cm3"] == pytest.approx(
        total * VOXEL_MM3 / 1000.0)
    assert result.measurements["flr_percent"] == pytest.approx(
        100.0 * left / total)
    assert result.measurements["resected_percent"] == pytest.approx(
        100.0 * taken / total)
    assert result.measurements["flr_percent"] + result.measurements[
        "resected_percent"] == pytest.approx(100.0)


def test_two_handed_fractions_survive_the_engine():
    """40 %, 4 and 4/9 % and a third: what the three masks are defined to be.

    192/480 is 0.4 exactly, 192/432 is 4/9 and 48/120 is 0.4 again - the last
    one a reminder that two livers of very different size can have the same FLR,
    which is why the absolute volume is reported next to the percentage.
    """
    plane = CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1))
    expected = {"box": (40.0, 0.576), "l": (100.0 * 4 / 9, 0.576),
                "two": (40.0, 0.144)}

    for mask, (flr, remaining_cm3) in expected.items():
        result = cases.engine_of("identity", mask).plan(plane)

        assert result.measurements["flr_percent"] == pytest.approx(flr)
        assert result.measurements["remaining_cm3"] == pytest.approx(
            remaining_cm3)


# ------------------------------------------------------------------- multi-step
def test_the_second_step_is_a_share_of_what_the_first_left_the_plan_of_the_whole():
    """Two denominators in one result, and both of them right.

    After the top slice is accepted there are 192 voxels of liver left, and the
    sagittal cut takes 64 of them: the step's FLR is 128/192, the plan's is
    128/480. Reading only the first would call a two-thirds remnant a
    future liver, which is the mistake §5.3 says the plan numbers exist to
    avoid.
    """
    engine = cases.engine_of("identity", "box")
    grid = cases.grid_of("identity")
    liver = cases.MASKS["box"][0] > 0
    top = ref.plane_removed(grid, (0.0, 0.0, 13.0), (0, 0, 1))
    side = ref.plane_removed(grid, (6.5, 0.0, 0.0), (1, 0, 0))

    engine.confirm(engine.plan(CuttingPlane(point=(0.0, 0.0, 13.0),
                                            normal=(0, 0, 1))))
    second = engine.plan(CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0)))
    taken = liver & (top | side)
    left = liver & ~(top | side)

    assert int(np.count_nonzero(liver & ~top)) == 192
    assert int(np.count_nonzero(liver & ~top & side)) == 64
    assert second.measurements["total_liver_cm3"] == pytest.approx(
        192 * VOXEL_MM3 / 1000.0)
    assert second.measurements["flr_percent"] == pytest.approx(
        100.0 * 128 / 192)
    assert second.measurements["plan_flr_percent"] == pytest.approx(
        100.0 * 128 / 480)
    assert second.measurements["original_liver_cm3"] == pytest.approx(LIVER_CM3)
    assert second.measurements["plan_remaining_cm3"] == pytest.approx(
        case_volume(left))
    assert second.measurements["plan_resected_cm3"] == pytest.approx(
        case_volume(taken))


def test_a_two_step_plan_adds_up_to_the_liver_it_started_from():
    """Accepted pieces + remnant = original liver, from three directions.

    288 voxels off the top, 64 of the 192 that remain off the right: 352 taken
    and 128 left, which is 480 - the liver - and no voxel counted twice. The
    engine's own conservation and plan checks report nothing, and the reference
    arithmetic agrees without being asked.
    """
    engine = cases.engine_of("identity", "box")
    grid = cases.grid_of("identity")
    liver = cases.MASKS["box"][0] > 0
    top = CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1))
    side = CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0))
    reference_top = ref.plane_removed(grid, top.point, top.normal)
    reference_side = ref.plane_removed(grid, side.point, side.normal)

    first = engine.plan(top)
    engine.confirm(first)
    second = engine.plan(side)
    engine.confirm(second)
    state = engine.accepted_state()

    taken_by_reference = liver & (reference_top | reference_side)
    left_by_reference = liver & ~(reference_top | reference_side)

    assert first.measurements["resected_cm3"] + second.measurements["resected_cm3"] \
        == pytest.approx(state.measurements["plan_resected_cm3"])
    assert state.measurements["plan_resected_cm3"] == pytest.approx(
        case_volume(taken_by_reference))
    assert state.measurements["plan_remaining_cm3"] == pytest.approx(
        case_volume(left_by_reference))
    assert state.measurements["plan_flr_percent"] == pytest.approx(
        100.0 * int(left_by_reference.sum()) / LIVER_VOXELS)
    assert state.measurements["original_liver_cm3"] == pytest.approx(LIVER_CM3)
    assert state.measurements["accepted_operations"] == 2 == \
        state.measurements["plan_operations"]
    assert state.warnings == []


def test_the_state_of_an_accepted_plan_is_measured_by_the_other_two():
    """`accepted_state` reports the whole plan: same liver, same pieces, once.

    The state's resected volume is the sum of what the two steps took, its
    remaining volume is the voxels neither cut reaches, and its FLR is that
    remnant over the organ the patient arrived with - all of them from counts
    this test makes with the reference grid.
    """
    engine = cases.engine_of("identity", "box")
    grid = cases.grid_of("identity")
    liver = cases.MASKS["box"][0] > 0
    for cut in (CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1)),
                CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0))):
        engine.confirm(engine.plan(cut))
    state = engine.accepted_state()

    left = liver & ~ref.plane_removed(grid, (0.0, 0.0, 13.0), (0, 0, 1)) \
               & ~ref.plane_removed(grid, (6.5, 0.0, 0.0), (1, 0, 0))
    taken = liver & ~left

    assert int(taken.sum()) + int(left.sum()) == LIVER_VOXELS
    assert state.resected_voxels == int(taken.sum())
    assert state.measurements["resected_cm3"] == pytest.approx(case_volume(taken))
    assert state.measurements["remaining_cm3"] == pytest.approx(case_volume(left))
    assert state.measurements["flr_percent"] == pytest.approx(
        itk_volume_cm3(left, SPACING) / LIVER_CM3 * 100.0, rel=1e-9)


# --------------------------------------------------------------------- voxel size
def test_the_same_voxels_measure_differently_when_the_voxels_are_a_different_size():
    """480 voxels of (1, 1.5, 2) mm are not 480 voxels of (2, 3, 4) mm.

    A volume that ignored spacing would be the single most convincing wrong
    number this project could produce, so each spacing is checked against its
    own arithmetic: 480 x the product of the spacings, in cm3.
    """
    for spacing in [(1.0, 1.0, 1.0), (0.8, 0.8, 0.8), (1.0, 1.5, 2.0),
                    (2.0, 3.0, 4.0), (0.625, 0.7, 1.3)]:
        ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=spacing,
                         origin=ORIGIN)
        engine = ResectionEngine(ct, {"liver": with_voxel_data(
            ct, cases.MASKS["box"][0])})
        measurement = engine.plan(
            CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1))).measurements

        assert measurement["voxel_mm3"] == pytest.approx(math.prod(spacing),
                                                        rel=1e-12)
        assert measurement["total_liver_cm3"] == pytest.approx(
            LIVER_VOXELS * math.prod(spacing) / 1000.0, rel=1e-12)
        assert measurement["resected_cm3"] + measurement["remaining_cm3"] \
            == pytest.approx(measurement["total_liver_cm3"], rel=1e-12)


def test_the_same_tissue_measures_the_same_at_two_resolutions():
    """The same 7 x 12 x 8 mm of tissue, once as 1 mm cubes and once as 2 mm.

    Coarse slices hold half the voxels and twice the volume in each of them,
    and the answer is the tissue: 0.672 cm3 either way. This is the property
    that lets a plan be measured on a downsampled grid, which is what
    `spacing_scale` in the distance maps does.
    """
    fine = box_mask((8, 12, 7), 0, 7, 0, 11, 0, 6)
    coarse = box_mask((4, 12, 7), 0, 3, 0, 11, 0, 6)

    fine_volume = volume_of((8, 12, 7), (1.0, 1.0, 1.0), fine)
    coarse_volume = volume_of((4, 12, 7), (1.0, 1.0, 2.0), coarse)

    assert int(fine.sum()) == 672 and int(coarse.sum()) == 336
    assert fine_volume == pytest.approx(0.672)
    assert coarse_volume == pytest.approx(0.672)
    assert itk_volume_cm3(fine, (1.0, 1.0, 1.0)) == pytest.approx(0.672, rel=1e-9)
    assert itk_volume_cm3(coarse, (1.0, 1.0, 2.0)) == pytest.approx(0.672, rel=1e-9)


# ----------------------------------------------------------- the margin band
def test_the_band_of_tissue_at_risk_is_the_slab_the_plane_describes():
    """`margin_band_cm3` for a flat cut, recomputed as |distance| <= margin.

    The band is the voxels whose centres lie within the margin of the surface,
    intersected with the liver, and for a plane that is a slab with two
    millimetre-numbered faces: at 3 mm around z = 13 mm the centres 10, 12, 14
    and 16 mm qualify and 8 and 18 do not, so it is four of the ten slices -
    192 voxels, 0.576 cm3 - whatever the spacing does to the rest of the grid.
    """
    engine = cases.engine_of("identity", "box")
    grid = cases.grid_of("identity")
    liver = cases.MASKS["box"][0] > 0
    distance = np.abs(ref.plane_distance(grid, (0.0, 0.0, 13.0), (0, 0, 1)))

    for margin, slices in [(2.0, 2), (3.0, 4), (5.5, 6), (7.0, 8)]:
        result = engine.plan(CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1)),
                             margin_mm=margin)
        band = liver & (distance <= margin)

        assert int(np.count_nonzero(band)) == slices * 8 * 6
        assert result.measurements["margin_band_cm3"] == pytest.approx(
            case_volume(band))
        assert result.measurements["safety_margin_mm"] == margin
        assert itk_volume_cm3(band, SPACING) == pytest.approx(
            case_volume(band), rel=1e-9)


# --------------------------------------------------------------- the check itself
def test_the_conservation_check_has_teeth():
    """A guard that never fires is not a guard.

    Halves that overlap by 0.06 cm3 - twenty voxels' worth of dilation, the
    kind of thing a resampling step would do - are 1.50 cm3 of a 1.44 cm3
    liver, and the check says so in the same sentence the engine would show the
    user. The tolerance is one voxel, 0.003 cm3, so the two cases here step
    either side of it rather than standing on it: half a voxel of slip is
    inside, two voxels is outside, and a slip of exactly one voxel lands on a
    comparison of two float sums, where 0.864 + 0.003 + 0.576 comes out as
    0.0030000000000001137 over the liver and gets reported. That is worth
    knowing, and it is
    not a defect: the guard is stated in whole voxels because a count is a
    whole number, and no real mistake is a third of one.
    """
    base = {"voxel_mm3": VOXEL_MM3, "total_liver_cm3": LIVER_CM3}

    assert conservation_problems(base | {"resected_cm3": 0.9,
                                         "remaining_cm3": 0.6}) == [
        "Volume is not conserved: 1.50 cm3 in the two halves against "
        "1.44 cm3 of liver."]
    assert conservation_problems(base | {"resected_cm3": 0.87,
                                         "remaining_cm3": 0.57}) == []
    assert conservation_problems(base | {"resected_cm3": 0.864 + 0.0015,
                                         "remaining_cm3": 0.576}) == []
    assert conservation_problems(base | {"resected_cm3": 0.864 + 0.006,
                                         "remaining_cm3": 0.576}) != []
