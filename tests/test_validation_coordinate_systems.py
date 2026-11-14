"""A2 objective B - physical coordinate transformations.

Everything the resection engine measures happens in patient millimetres while
everything it stores lives in voxel indices, and one sentence connects them:

    physical = origin + direction . (spacing x (index + 1/2))

This file checks that sentence from four sides: against SimpleITK's own
index-to-physical transform (the authority the convention comes from), against
the engine's `voxel_to_patient`, against analytic voxel counts that only come
out right if the +1/2, the anisotropic spacing and the direction matrix are all
right, and against frames that are rotated or mirrored.

The shared grid is small enough to write the arithmetic out by hand: (Z, Y, X) =
(10, 8, 6) voxels at (X, Y, Z) spacing (1.0, 1.5, 2.0) mm from origin
(3.0, -2.0, 5.0) mm, so a voxel is 3.0 mm3, the box is 480 voxels = 1440 mm3
= 1.44 cm3, and the voxel centres sit at

    x = 3.0 + 1.0(i + 1/2) = 3.5, 4.5, 5.5, 6.5, 7.5, 8.5
    y = -2.0 + 1.5(j + 1/2) = -1.25, 0.25, 1.75, ..., 9.25
    z = 5.0 + 2.0(k + 1/2) = 6, 8, 10, ..., 24

Mathematical validation only - nothing here makes a clinical claim.
"""
import numpy as np
import pytest

from src.resection_module.cutting_plane import CuttingPlane
from src.resection_module.geometry import grid_box
from src.resection_module.resection_geometry import BezierCut
from src.resection_module.resection_volumetry import volume_cm3
from synthetic import make_volume
import validation_reference as ref

SHAPE = (10, 8, 6)                 # (Z, Y, X)
SPACING = (1.0, 1.5, 2.0)          # (X, Y, Z)
ORIGIN = (3.0, -2.0, 5.0)
IDENTITY = (1, 0, 0, 0, 1, 0, 0, 0, 1)

VOXEL_MM3 = 3.0                    # 1.0 x 1.5 x 2.0
LIVER_VOXELS = 480                 # 10 x 8 x 6
LIVER_MM3 = 1440.0

# Five orthonormal frames, one of them mirrored: a negative determinant is what
# an LPS/RAS flip looks like in the direction matrix, and it is the case an
# implementation that applied the matrix the wrong way round would get wrong in
# the opposite direction.
FRAMES = {
    "identity": (IDENTITY, ORIGIN),
    "mirrored": (tuple(ref.mirrored_matrix(-1, 1, 1).ravel()), ORIGIN),
    "rz-90": (tuple(ref.rotation_matrix((0, 0, 1), -90).ravel()), ORIGIN),
    "rz30": (tuple(ref.rotation_matrix((0, 0, 1), 30).ravel()), ORIGIN),
    "rx-20": (tuple(ref.rotation_matrix((1, 0, 0), -20).ravel()), ORIGIN),
}

# The normals used for the oblique cases. None of them runs through a voxel
# centre of this grid, in any of the five frames, so the centred cases below
# have no ties to argue about; the tie case is tested on its own.
NORMALS = [(0, 0, 1), (1, 0, 0), (1, 1, 1)]


def grid(frame: str = "identity") -> ref.Grid:
    direction, origin = FRAMES[frame]
    return ref.Grid(SHAPE, SPACING, origin, direction)


def volume(frame: str = "identity"):
    direction, origin = FRAMES[frame]
    return make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING,
                       origin=origin, direction=direction)


def whole_liver() -> np.ndarray:
    """The whole box: a liver whose analytic volume is known exactly."""
    return np.ones(SHAPE, dtype=bool)


BOX = grid_box(SHAPE)


# ---------------------------------------------------------------- the definition
@pytest.mark.parametrize("frame", sorted(FRAMES))
def test_a_voxel_centre_is_the_itk_physical_point_of_the_grid(frame):
    """The reference is checked before it is allowed to check anything else.

    SimpleITK is where the project's grid convention comes from, so the
    definition is compared with `TransformContinuousIndexToPhysicalPoint`
    voxel by voxel, in every frame.
    """
    sitk = pytest.importorskip("SimpleITK")
    direction, origin = FRAMES[frame]
    image = sitk.GetImageFromArray(np.zeros(SHAPE, dtype=np.int16))
    image.SetSpacing(SPACING)
    image.SetOrigin(origin)
    image.SetDirection(direction)

    centres = grid(frame).centres_mm()
    for k in range(SHAPE[0]):
        for j in range(SHAPE[1]):
            for i in range(SHAPE[2]):
                found = image.TransformContinuousIndexToPhysicalPoint(
                    (i + 0.5, j + 0.5, k + 0.5))
                assert found == pytest.approx(centres[k, j, i], abs=1e-9)


@pytest.mark.parametrize("frame", sorted(FRAMES))
def test_the_engine_and_the_reference_agree_on_every_voxel_centre(frame):
    """`voxel_to_patient` is the production half of the same definition."""
    reference = grid(frame)
    found = volume(frame).voxel_to_patient((reference.indices() + 0.5).reshape(-1, 3))

    assert found == pytest.approx(reference.centres_mm().reshape(-1, 3), rel=1e-12)


@pytest.mark.parametrize("frame", sorted(FRAMES))
def test_the_grid_is_symmetric_about_its_own_centre(frame):
    """Reflecting a centre in the grid centre gives the opposite voxel's centre.

    Point symmetry is what makes a centred plane halve a rectangular liver, and
    it has to hold whatever the direction matrix says: `2 x centre - x` must be
    exactly the centre of the voxel read back to front, index for index.
    """
    centres = grid(frame).centres_mm()
    middle = centres.reshape(-1, 3).mean(axis=0)

    assert 2.0 * middle - centres == pytest.approx(centres[::-1, ::-1, ::-1],
                                                   abs=1e-9)


# ---------------------------------------------------------------- axis-aligned cuts
def test_an_axial_plane_divides_the_liver_at_a_known_depth():
    """z = 13 mm: centres sit at 6, 8, 10, ..., so k = 4..9 are past it.

    Six of ten slices, so 6 x 8 x 6 = 288 voxels. Physically the specimen is a
    cuboid 6 mm (x) by 12 mm (y) by 12 mm (z) = 864 mm3, which is what the
    voxel arithmetic has to reproduce: 288 x 3.0 mm3 = 864 mm3.
    """
    plane = CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1))
    removed = plane.removes(volume(), BOX)

    assert np.array_equal(removed, ref.plane_removed(grid(), (0.0, 0.0, 13.0),
                                                     (0, 0, 1)))
    assert int(np.count_nonzero(removed)) == 288
    assert VOXEL_MM3 == pytest.approx(np.prod(SPACING))
    assert volume_cm3(whole_liver(), SPACING) == pytest.approx(LIVER_MM3 / 1000.0)
    assert volume_cm3(removed, SPACING) == pytest.approx(0.864)
    assert volume_cm3(removed, SPACING) == pytest.approx(6.0 * 12.0 * 12.0 / 1000.0)
    assert volume_cm3(whole_liver() & ~removed, SPACING) == pytest.approx(0.576)


def test_a_sagittal_plane_leaves_the_voxels_it_runs_through():
    """x = 6.5 mm is exactly the centre of column i = 3.

    The classification is a strict `> 0`, so a voxel the surface runs through
    belongs to the remnant and only columns 4 and 5 are taken: 160 voxels =
    480 mm3. Being one column out is what an implementation that broke the tie
    the other way, or forgot the +1/2, would report.
    """
    point, normal = (6.5, 0.0, 0.0), (1, 0, 0)
    plane = CuttingPlane(point=point, normal=normal)
    distance = plane.signed_distance_mm(volume(), BOX)

    assert np.abs(distance[0, 0, :]) == pytest.approx(np.abs(np.arange(6) - 3.0))
    assert float(np.abs(distance).min()) == 0.0, "the tie is exact, not rounded"
    assert int(np.count_nonzero(distance[:, :, 3])) == 0
    assert int(np.count_nonzero(plane.removes(volume(), BOX))) == 160
    assert volume_cm3(plane.removes(volume(), BOX), SPACING) == pytest.approx(0.480)


def test_a_coronal_plane_measures_y_in_millimetres_not_in_rows():
    """y = 8.75 mm: centres sit at -1.25 + 1.5j, so only j = 7 is past it.

    One row of 1.5 mm, so 60 voxels = 180 mm3. Ask for "the seventh row" as if
    the voxels were cubic and this plane takes nothing at all, because the
    spacing is anisotropic and the millimetres decide.
    """
    point, normal = (0.0, 8.75, 0.0), (0, 1, 0)
    removed = CuttingPlane(point=point, normal=normal).removes(volume(), BOX)

    assert np.array_equal(removed, ref.plane_removed(grid(), point, normal))
    assert int(np.count_nonzero(removed)) == 60
    assert volume_cm3(removed, SPACING) == pytest.approx(0.180)
    # Axis 1 of a (Z, Y, X) array is Y: the plane takes the last row and none
    # of the others. Asking the wrong axis is the oldest mistake in this code.
    assert not np.any(removed[:, :-1]), "only the last row of the liver is taken"


def test_a_cut_is_measured_at_voxel_centres_not_at_corners():
    """A plane between a corner and the next centre tells the two apart.

    x = 6.25 mm sits between the corner at 6.0 and the centre at 6.5: sampling
    centres takes columns 3, 4 and 5 (240 voxels), sampling corners takes only
    columns 4 and 5 (160). z = 7 mm does the same along the 2 mm axis, where
    the corner answer is 384 voxels (k = 2..9) and the centre answer 432
    (k = 1..9). Both wrong-but-plausible numbers are computed here from the
    index arithmetic by hand, and the engine has to match the centre one.
    """
    def corner_count(plane_point, normal):
        """The count a corner-sampled grid would give, hand-derived per case."""
        if normal == (1, 0, 0):
            return len([i for i in range(6) if 3.0 + i > plane_point[0]]) * 80
        return len([k for k in range(10) if 5.0 + 2.0 * k > plane_point[2]]) * 48

    for point, normal, centre_answer in (((6.25, 0.0, 0.0), (1, 0, 0), 240),
                                         ((0.0, 0.0, 7.0), (0, 0, 1), 432)):
        removed = CuttingPlane(point=point, normal=normal).removes(volume(), BOX)

        assert int(np.count_nonzero(removed)) == centre_answer
        assert corner_count(point, normal) != centre_answer
        assert int(np.count_nonzero(removed)) != corner_count(point, normal)


def test_flipping_the_normal_keeps_the_surface_and_moves_the_specimen():
    """The two sides of one plane, and the voxels on it that belong to neither.

    Flipping takes the other half-space: 160 voxels one way, 240 the other.
    They cannot overlap - a voxel is on one side of a plane or the other - but
    they do not add up to the liver either: 160 + 240 = 400, and the missing 80
    are the column the surface runs through, which a strict `> 0` leaves with
    the remnant whichever way the normal points. That is the tie convention
    made visible, and it is why the halves of a real plan always add up to the
    whole organ.
    """
    plane = CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0))
    here = plane.removes(volume(), BOX)
    there = plane.flipped().removes(volume(), BOX)
    on_the_surface = np.zeros(SHAPE, dtype=bool)
    on_the_surface[:, :, 3] = True

    assert int(np.count_nonzero(here)) == 160
    assert int(np.count_nonzero(there)) == 240
    assert int(np.count_nonzero(here & there)) == 0
    assert np.array_equal(~(here | there), on_the_surface)
    assert int(np.count_nonzero(here)) + int(np.count_nonzero(there)) \
        + int(np.count_nonzero(on_the_surface)) == LIVER_VOXELS
    assert plane.signed_distance_mm(volume(), BOX) == pytest.approx(
        -plane.flipped().signed_distance_mm(volume(), BOX))


# --------------------------------------------------------- origin and direction
def test_moving_the_origin_moves_the_anatomy_not_the_cut():
    """The same plane in millimetres, a 2 mm origin shift: one slice of change.

    Nothing about the cut moved; the liver did, one row along z (the spacing
    there being 2.0 mm), so the specimen gains exactly the slice that came down
    past the plane: 288 voxels become 336, and the difference is one 6 x 8 row
    of them. Read the other way - the plane sliding 2 mm through a still liver -
    the answer would be 240, and the two are 96 voxels apart.
    """
    plane = CuttingPlane(point=(0.0, 0.0, 13.0), normal=(0, 0, 1))
    shifted = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING,
                          origin=(3.0, -2.0, 7.0), direction=IDENTITY)

    here = plane.removes(volume(), BOX)
    there = plane.removes(shifted, BOX)

    assert int(np.count_nonzero(here)) == 288
    assert int(np.count_nonzero(there)) == 336
    assert int(np.count_nonzero(there ^ here)) == 48, "exactly one slice"
    gained = np.zeros(SHAPE, dtype=bool)
    gained[3] = True
    assert np.array_equal(there ^ here, gained)
    assert np.array_equal(there, ref.plane_removed(
        ref.Grid(SHAPE, SPACING, (3.0, -2.0, 7.0), IDENTITY),
        (0.0, 0.0, 13.0), (0, 0, 1)))


def test_a_mirrored_direction_matrix_reads_the_axis_backwards():
    """diag(-1, 1, 1) with the origin on the far face: same anatomy, reversed.

    x = 9.0 - (i + 1/2) covers exactly the millimetres that
    x = 3.0 + (i + 1/2) covers, so the plane at x = 6.5 takes the same 160
    voxels - just the mirror-image columns. A direction matrix applied the wrong
    way round would take the wrong side of the organ here.
    """
    mirrored_direction = tuple(ref.mirrored_matrix(-1, 1, 1).ravel())
    mirrored_grid = ref.Grid(SHAPE, SPACING, (9.0, -2.0, 5.0), mirrored_direction)
    mirrored_volume = make_volume(np.zeros(SHAPE, dtype=np.int16),
                                  spacing=SPACING, origin=(9.0, -2.0, 5.0),
                                  direction=mirrored_direction)
    plane = CuttingPlane(point=(6.5, 0.0, 0.0), normal=(1, 0, 0))

    here = plane.removes(volume(), BOX)
    there = plane.removes(mirrored_volume, BOX)

    assert mirrored_grid.centres_mm()[:, :, ::-1] == pytest.approx(
        grid().centres_mm(), abs=1e-9)
    assert np.array_equal(there, here[:, :, ::-1])
    assert np.flatnonzero(there.any(axis=(0, 1))).tolist() == [0, 1]
    assert np.array_equal(there, ref.plane_removed(mirrored_grid, (6.5, 0, 0),
                                                   (1, 0, 0)))
    assert volume_cm3(there, SPACING) == pytest.approx(volume_cm3(here, SPACING))


@pytest.mark.parametrize("frame", sorted(FRAMES))
def test_the_distance_field_steps_by_the_projection_of_the_physical_index_step(
        frame):
    """Two neighbouring centres are one spacing apart along one patient axis.

    So the distance to a plane changes, between them, by the projection of that
    physical step on the plane's normal - which is the entire content of an
    anisotropic, rotated distance field. The expectation is built from the
    direction matrix and the spacing directly; the engine's float32 field has to
    step by exactly that much between every pair of neighbours, and the float64
    reference by exactly that much too.
    """
    direction, _ = FRAMES[frame]
    matrix = np.asarray(direction, dtype=float).reshape(3, 3)
    point, normal = (1.0, 2.0, 3.0), (1, 2, 2)
    distance = CuttingPlane(point=point, normal=normal).signed_distance_mm(
        volume(frame), BOX)

    for array_axis, patient_axis in enumerate((2, 1, 0)):     # (Z, Y, X)
        step = matrix @ (np.eye(3)[patient_axis] * SPACING[patient_axis])
        expected = float(step @ ref.unit(normal))
        reference = ref.plane_distance(grid(frame), point, normal)

        assert np.diff(reference, axis=array_axis) == pytest.approx(expected,
                                                                   rel=1e-12)
        # float32 round-off on a field of this size is a few millionths.
        assert np.diff(distance, axis=array_axis) == pytest.approx(expected,
                                                                  abs=1e-5)


# ------------------------------------------------------------------ centred cuts
@pytest.mark.parametrize("frame", sorted(FRAMES))
@pytest.mark.parametrize("normal", NORMALS)
def test_a_plane_through_the_centre_of_a_rectangular_liver_halves_it(frame, normal):
    """Point symmetry does the work, and it is frame-independent.

    A rectangular grid is symmetric about its centre, so every voxel has a twin
    the same distance on the opposite side of a plane through that centre. The
    two halves therefore hold the same number of voxels - 240 of 480 - in any
    frame and however oblique the plane, as long as the surface misses every
    voxel centre, which these normals do.
    """
    reference = grid(frame)
    centre = reference.centres_mm().reshape(-1, 3).mean(axis=0)
    distance = ref.plane_distance(reference, centre, normal)
    assert float(np.abs(distance).min()) > ref.FLOAT32_TOLERANCE_MM

    found = CuttingPlane(point=centre, normal=normal).removes(volume(frame), BOX)
    expected = ref.plane_removed(reference, centre, normal)

    assert np.array_equal(found, expected)
    assert int(np.count_nonzero(expected)) == LIVER_VOXELS // 2


def test_a_centred_plane_that_runs_through_centres_is_decided_by_round_off():
    """The same symmetry, with the ties named instead of hidden.

    (1, 2, 2) through the centre of this grid runs through 12 voxel centres.
    Those are the only voxels the halves cannot be predicted for, and the
    statement is exact: away from the surface, the specimen is the twin of what
    the remnant is not, and the two halves differ by exactly the ties.
    """
    reference = grid()
    centre = reference.centres_mm().reshape(-1, 3).mean(axis=0)
    distance = ref.plane_distance(reference, centre, (1, 2, 2))
    ties = np.abs(distance) <= ref.FLOAT32_TOLERANCE_MM
    found = CuttingPlane(point=centre, normal=(1, 2, 2)).removes(volume(), BOX)

    assert int(np.count_nonzero(ties)) == 12
    assert np.array_equal(found & ~ties, ~(found[::-1, ::-1, ::-1]) & ~ties)
    assert int(np.count_nonzero(found & ~ties)) == (
        int(np.count_nonzero(~ties)) // 2)


# ------------------------------------------------------------- the curved surface
def test_the_curved_surface_is_the_plane_minus_its_bump():
    """The Bezier field is the plane distance less 3t(1 - t) . 3s(1 - s) . bulge.

    Three things follow from that formula and from nothing else, so all three
    are checked against numbers written out by hand: with no bulge the surface
    is the plane; at the patch centre both Bernstein factors are 3/4, so the
    surface rises 9/16 of the bulge; and on the border of the patch, and beyond
    it, the factors are 0, so the field is exactly the plane distance again.
    The centre of the patch is the plane's own reference point, which is why
    none of this depends on which (u, v) axes the implementation picked.
    """
    engine_volume = volume()
    point = (6.5, 3.25, 13.0)          # a voxel centre: (u, v) = (0, 0) exactly
    plane = CuttingPlane(point=point, normal=(0, 0, 1))
    curved = BezierCut(plane=plane, bulge_mm=2.0, half_width_mm=3.0,
                       half_height_mm=3.0)

    flat = plane.signed_distance_mm(engine_volume, BOX)
    field = curved.signed_distance_mm(engine_volume, BOX)

    # (i, j, k) = (3, 3, 4) is the voxel at the patch centre, 1 mm above the
    # plane, pushed 9/16 x 2 mm below it. The border and outside cases are
    # written with the array axes in (Z, Y, X) order, which is the whole reason
    # this test exists: the plane's own u and v are the X and Y axes here.
    assert float(flat[4, 3, 3]) == pytest.approx(1.0)
    assert float(field[4, 3, 3]) == pytest.approx(1.0 - 9.0 / 16.0 * 2.0)
    assert field[:, 1, :] == pytest.approx(flat[:, 1, :])       # v = -3 mm
    assert field[:, 5, :] == pytest.approx(flat[:, 5, :])       # v = +3 mm
    assert field[:, :, 0] == pytest.approx(flat[:, :, 0])       # u = -3 mm
    assert field[:, 0, :] == pytest.approx(flat[:, 0, :])       # outside, |v| > 3
    assert field[:, 6, :] == pytest.approx(flat[:, 6, :])       # outside, |v| > 3
    assert field == pytest.approx(
        ref.bezier_distance(grid(), point, (0, 0, 1), 2.0, 3.0, 3.0), abs=1e-5)
    assert np.array_equal(
        BezierCut(plane=plane, bulge_mm=0.0, half_width_mm=3.0,
                  half_height_mm=3.0).removes(engine_volume, BOX),
        plane.removes(engine_volume, BOX))

