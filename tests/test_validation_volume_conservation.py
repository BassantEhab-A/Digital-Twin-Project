"""A2 objective A - volume conservation, for every supported cutting geometry.

Volume is counted, never meshed: `N x Sx x Sy x Sz` is exactly the tissue the
mask claims, so a conservation check is a statement about arithmetic, not about
marching cubes. This file says that four times over, once per cutting method,
with numbers written out by hand for a 10 x 8 x 6 grid of
(X, Y, Z) (1.0, 1.5, 2.0) mm voxels - a 3.0 mm3 voxel and a 1440 mm3 liver -
and then 60 times over again, as a sweep of four methods, five direction
frames and three liver shapes.

The tolerance used where the engine and the reference differ is not a fudge
factor. The two can only disagree about a voxel that lies on the cutting
surface itself, where the engine's float32 distance is decided by round-off, so
the volume difference is allowed at most one voxel volume per such voxel and
nothing else: the count of permitted voxels comes from the disagreement itself.

Mathematical validation - the volumes are of synthetic masks, not of patients.
"""
import numpy as np
import pytest

from src.resection_module.cutting_plane import CuttingPlane
from src.resection_module.geometry import with_voxel_data
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_geometry import (
    BezierCut,
    MultiPlaneCut,
    SplineCut,
)
from synthetic import box_mask, l_mask, make_volume, two_blob_mask
import validation_cases as cases
import validation_reference as ref

SHAPE = cases.SHAPE
SPACING = cases.SPACING
ORIGIN = cases.ORIGIN
VOXEL_MM3 = 3.0
LIVER_VOXELS = 480
LIVER_CM3 = 1.44

# The island of the fixed spline case: eight control points on a 3.5 x 3.0 mm
# ellipse around (6.5, 3.25, 15.0) mm, swept 6.0 mm along its normal.
SPLINE_CENTRE = (6.5, 3.25, 15.0)
SPLINE_SEMI_U = 3.5
SPLINE_SEMI_V = 3.0
SPLINE_SWEEP_MM = 6.0
SPLINE_VOXELS = 72                    # counted by hand off the loop, see below

# The curved surface of the fixed Bezier case, on the same axial plane as the
# first plane case so its volumes can be compared with 288 voxels.
BEZIER_PLANE_POINT = (6.5, 3.25, 13.0)
BEZIER_HALF_MM = 3.0


def ct(direction=cases.FRAMES["identity"]):
    return make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING,
                       origin=ORIGIN, direction=direction)


def engine_for(mask, direction=cases.FRAMES["identity"]) -> ResectionEngine:
    volume = ct(direction)
    return ResectionEngine(volume, {"liver": with_voxel_data(volume, mask)})


def spline_control_points(centre=SPLINE_CENTRE, semi_u=SPLINE_SEMI_U,
                          semi_v=SPLINE_SEMI_V, normal=(0, 0, 1)):
    """Eight points on an ellipse, written here rather than by `SplineCut.ellipse`."""
    u_axis, v_axis = ref.in_plane_axes(normal)
    angles = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
    return [tuple(np.asarray(centre, dtype=float)
                  + semi_u * np.cos(a) * u_axis + semi_v * np.sin(a) * v_axis)
            for a in angles]


# ------------------------------------------------------- one case per method
def test_a_plane_takes_a_cuboid_whose_volume_is_written_down():
    """z = 13 mm of a liver spanning z 5-25 mm: 6 mm x 12 mm x 12 mm = 864 mm3.

    The engine's own three numbers have to add up to the liver it was given,
    and each of them has to be the volume of a cuboid that can be measured with
    a ruler: 864 mm3 of specimen, 576 mm3 of remnant, 1440 mm3 of liver.
    """
    engine = engine_for(box_mask(SHAPE, 0, 9, 0, 7, 0, 5))
    result = engine.plan(CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1)))
    measurements = result.measurements

    assert measurements["total_liver_cm3"] == pytest.approx(LIVER_CM3)
    assert measurements["resected_cm3"] == pytest.approx(0.864)
    assert measurements["remaining_cm3"] == pytest.approx(0.576)
    assert measurements["resected_cm3"] + measurements["remaining_cm3"] \
        == pytest.approx(measurements["total_liver_cm3"])
    assert result.resected_voxels + result.remaining_voxels == LIVER_VOXELS
    assert measurements["resected_percent"] + measurements["flr_percent"] \
        == pytest.approx(100.0)
    assert not any("not conserved" in warning for warning in result.warnings)


def test_two_planes_conserve_volume_by_inclusion_and_exclusion():
    """A wedge: the union of two half-spaces, counted the way a set is counted.

    The axial plane takes 288 voxels, the sagittal one 160, and the voxels both
    of them take - k = 4..9 and i = 4,5 - are 6 x 8 x 2 = 96. So the specimen
    is 288 + 160 - 96 = 352 voxels = 1056 mm3 and the remnant is the remaining
    128 = 384 mm3; together exactly the 1440 mm3 liver.
    """
    engine = engine_for(box_mask(SHAPE, 0, 9, 0, 7, 0, 5))
    cut = MultiPlaneCut(planes=(CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1)),
                                CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0))))
    result = engine.plan(cut)
    measurements = result.measurements

    assert result.resected_voxels == 288 + 160 - 96 == 352
    assert measurements["resected_cm3"] == pytest.approx(1.056)
    assert measurements["remaining_cm3"] == pytest.approx(0.384)
    assert measurements["resected_cm3"] + measurements["remaining_cm3"] \
        == pytest.approx(LIVER_CM3)
    assert not any("not conserved" in warning for warning in result.warnings)


def test_a_spline_island_measures_what_the_ellipse_it_was_cut_from_roughly_says():
    """The core-out island: 72 voxels = 216 mm3, and the continuum says 198 mm3.

    The exact number is the reference's and the hand count of the loop; the
    analytic ellipse volume it is compared against, pi x 3.5 x 3.0 x 6.0 =
    197.92 mm3, can only be a tolerance check, because a 3.5 mm radius on
    1.0 x 1.5 mm voxels is a coarse picture of a curve. Ten per cent is the
    order of a one-voxel boundary error at that radius, and the island is
    within it.
    """
    points = spline_control_points()
    expected = ref.spline_removed(cases.grid_of("identity"), (0, 0, 1), points,
                                 SPLINE_SWEEP_MM)
    continuum_mm3 = np.pi * SPLINE_SEMI_U * SPLINE_SEMI_V * SPLINE_SWEEP_MM

    assert int(np.count_nonzero(expected)) == SPLINE_VOXELS
    assert abs(SPLINE_VOXELS * VOXEL_MM3 - continuum_mm3) / continuum_mm3 < 0.10

    engine = engine_for(box_mask(SHAPE, 0, 9, 0, 7, 0, 5))
    result = engine.plan(SplineCut(normal=(0, 0, 1), control_points=points,
                                   sweep_mm=SPLINE_SWEEP_MM))
    measurements = result.measurements

    assert result.resected_voxels == SPLINE_VOXELS
    assert measurements["resected_cm3"] == pytest.approx(0.216)
    assert measurements["remaining_cm3"] == pytest.approx(1.224)
    assert measurements["resected_cm3"] + measurements["remaining_cm3"] \
        == pytest.approx(LIVER_CM3)


def test_a_curved_surface_never_loses_volume_it_cannot_have_moved():
    """A bulge pushes the surface away from the specimen, monotonically.

    With no bulge the curved surface *is* its plane, and the volumes agree to
    the voxel: 288. Every millimetre of bulge lowers the middle of the surface
    into the remnant, so the specimen can only shrink - never grow - and the
    two halves still add up to 1440 mm3 at every step of the sweep over bulge.
    """
    engine = engine_for(box_mask(SHAPE, 0, 9, 0, 7, 0, 5))
    plane = CuttingPlane(point=BEZIER_PLANE_POINT, normal=(0, 0, 1))
    flat = engine.plan(plane)
    previous = None

    assert flat.resected_voxels == 288

    for bulge in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0):
        cut = BezierCut(plane=plane, bulge_mm=bulge, half_width_mm=BEZIER_HALF_MM,
                        half_height_mm=BEZIER_HALF_MM)
        result = engine.plan(cut)
        removed = result.resected.voxel_data > 0

        assert result.measurements["resected_cm3"] + result.measurements[
            "remaining_cm3"] == pytest.approx(LIVER_CM3)
        assert np.count_nonzero(removed) == result.resected_voxels
        if bulge == 0.0:
            assert np.array_equal(result.resected.voxel_data,
                                  flat.resected.voxel_data)
        if previous is not None:
            assert not np.any(removed & ~previous), (
                f"a bulge of {bulge} mm took tissue the flatter surface left")
        previous = removed


# ------------------------------------------------------------- the sweep, again
@pytest.mark.parametrize(("method", "frame", "mask"), cases.case_ids())
def test_the_two_halves_always_add_up_to_the_liver(method, frame, mask):
    """Conservation, for every method in every frame on every liver shape.

    Nothing here needs the reference: the two halves are cut out of the same
    mask, so their volumes must add up to the liver's exactly - to the voxel,
    not within a tolerance, because both counts are integers of the same
    voxel volume. The engine is also asked to say so itself, by not warning.
    """
    case = cases.build(method, frame, mask)
    result = case.engine.plan(case.cut)
    measurements = result.measurements
    original = int(np.count_nonzero(case.liver))

    assert original == cases.MASKS[mask][1]
    assert result.resected_voxels + result.remaining_voxels == original
    assert measurements["resected_cm3"] + measurements["remaining_cm3"] \
        == pytest.approx(measurements["total_liver_cm3"], abs=1e-9)
    assert measurements["total_liver_cm3"] == pytest.approx(
        original * VOXEL_MM3 / 1000.0)
    assert measurements["voxel_mm3"] == pytest.approx(VOXEL_MM3)
    assert not any("not conserved" in warning for warning in result.warnings)
    assert 0 < result.resected_voxels < original, "the case must divide tissue"


@pytest.mark.parametrize(("method", "frame", "mask"), cases.case_ids())
def test_the_measured_volumes_are_the_reference_volumes(method, frame, mask):
    """The same 60 cuts, measured against an implementation written from the
    definitions instead of sharing them.

    Where the two disagree the disagreement is bounded, and bounded by
    something real: a voxel lying on the cutting surface can be classified by
    float32 round-off, and the volumes are then allowed exactly that many
    voxel volumes - never more, and never for a voxel away from the surface.
    """
    case = cases.build(method, frame, mask)
    result = case.engine.plan(case.cut)
    apart = ref.check_classification(case.liver, case.reference,
                                     result.resected.voxel_data > 0)

    allowed = apart["voxels"]
    expected_resected = int(np.count_nonzero(case.liver & case.reference))
    expected_remaining = int(np.count_nonzero(case.liver & ~case.reference))

    # Counted in voxels, where the agreement is exact: every voxel the two
    # answers differ over is accounted for by name, on both halves at once.
    assert result.resected_voxels == expected_resected - apart["left_behind"] \
        + apart["taken_as_well"]
    assert result.remaining_voxels == expected_remaining + apart["left_behind"] \
        - apart["taken_as_well"]
    assert abs(result.resected_voxels - expected_resected) <= allowed
    assert abs(result.remaining_voxels - expected_remaining) <= allowed

    # The same bound in centimetres cubed, with a hair of slack to state it at
    # all: the tolerance is a whole number of voxel volumes, and a float sum
    # lands on the boundary rather than strictly under it.
    assert result.measurements["resected_cm3"] == pytest.approx(
        expected_resected * VOXEL_MM3 / 1000.0,
        abs=allowed * VOXEL_MM3 / 1000.0 + 1e-12)
    assert result.measurements["remaining_cm3"] == pytest.approx(
        expected_remaining * VOXEL_MM3 / 1000.0,
        abs=allowed * VOXEL_MM3 / 1000.0 + 1e-12)


# --------------------------------------------------------------- edge geometries
def test_a_surface_that_misses_the_liver_still_conerves_volume():
    """Nothing taken, everything left: the trivial split is still a split.

    A plane 400 mm above the liver removes no voxels, so the specimen is 0 cm3
    and the remnant is the whole 1.44 cm3 organ. The percentages have to be 0
    and 100 and the conservation check has to be quiet.
    """
    engine = engine_for(box_mask(SHAPE, 0, 9, 0, 7, 0, 5))
    result = engine.plan(CuttingPlane(point=(0.0, 0.0, 4.0e2), normal=(0, 0, 1)))

    assert result.resected_voxels == 0
    assert result.remaining_voxels == LIVER_VOXELS
    assert result.measurements["resected_cm3"] == pytest.approx(0.0)
    assert result.measurements["flr_percent"] == pytest.approx(100.0)
    assert not any("not conserved" in warning for warning in result.warnings)


def test_a_surface_that_takes_the_whole_liver_leaves_nothing_to_divide():
    """The other trivial split, which is the one that used to divide by zero.

    With the specimen the whole liver, the remnant is 0 cm3 and the FLR is 0 %,
    and the engine says in words that there is no liver left rather than
    reporting a percentage of nothing.
    """
    engine = engine_for(box_mask(SHAPE, 0, 9, 0, 7, 0, 5))
    result = engine.plan(CuttingPlane(point=(0.0, 0.0, 4.0e2), normal=(0, 0, -1)))

    assert result.resected_voxels == LIVER_VOXELS
    assert result.remaining_voxels == 0
    assert result.measurements["remaining_cm3"] == pytest.approx(0.0)
    assert result.measurements["flr_percent"] == pytest.approx(0.0)
    assert result.measurements["resected_percent"] == pytest.approx(100.0)
    assert any("No liver remains" in warning for warning in result.warnings)


def test_a_disconnected_liver_conerves_volume_like_any_other():
    """Two blobs, 60 voxels each: the arithmetic never asks how many pieces.

    Volumetry counts voxels, so a remnant in two components is measured the
    same way one in three is - 120 voxels, 360 mm3, 0.36 cm3 - and a cut down
    the middle of the gap between them takes exactly one of the two.
    """
    mask = two_blob_mask(SHAPE, (0, 4, 0, 3, 0, 2), (5, 9, 4, 7, 3, 5))
    engine = engine_for(mask)
    result = engine.plan(CuttingPlane(point=(5.5, 0.0, 0.0), normal=(1, 0, 0)))

    assert result.measurements["total_liver_cm3"] == pytest.approx(0.360)
    assert result.resected_voxels == 60
    assert result.remaining_voxels == 60
    assert result.measurements["resected_cm3"] + result.measurements[
        "remaining_cm3"] == pytest.approx(0.360)
    assert result.measurements["flr_percent"] == pytest.approx(50.0)


def test_a_concave_liver_conerves_volume_across_its_notch():
    """The L: 480 voxels less a 4 x 4 x 3 notch, so 432 of them = 1296 mm3.

    A bounding-box algorithm would report 1440 mm3 for this mask and take the
    notch as tissue; the voxel count cannot be fooled, and the cut through the
    notch removes exactly the tissue that is there.
    """
    mask = l_mask(SHAPE, (0, 9, 0, 7, 0, 5), (6, 9, 4, 7, 3, 5))
    engine = engine_for(mask)
    plane = CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1))
    result = engine.plan(plane)

    assert result.measurements["total_liver_cm3"] == pytest.approx(1.296)
    assert np.count_nonzero(mask) == 432 == 480 - 4 * 4 * 3
    # Slices k = 4 and 5 are whole (48 voxels each); k = 6..9 have lost the
    # notch's 4 rows x 3 columns, so 36 each. The plane takes all of them.
    assert result.resected_voxels == 2 * 48 + 4 * 36 == 240
    assert result.remaining_voxels == 432 - 240 == 192
    assert result.measurements["resected_cm3"] + result.measurements[
        "remaining_cm3"] == pytest.approx(1.296)
