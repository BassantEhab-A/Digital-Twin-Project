"""Stage 3 - planar cut geometry and the liver partition it produces.

Every classification test is checked against a slow, obvious reference
implementation that asks MedicalVolume where each voxel centre is, because a
mistake in the fast gradient maths is otherwise invisible.
"""
import numpy as np
import pytest

from src.resection_module.cutting_plane import (
    AXIS_NORMALS,
    CuttingPlane,
    in_plane_axes,
    liver_bounding_box,
    partition_liver,
)
from src.resection_module.geometry import bbox_axes, crop_to_bbox
from synthetic import IDENTITY_3X3, box_mask, make_volume, rotated_direction

SHAPE = (12, 14, 16)      # (Z, Y, X)
SPACING = (1.0, 2.0, 3.0)
ORIGIN = (-7.0, 11.0, 2.5)


def reference_distances(volume, plane, box):
    """d(x) = (x - point) . normal for every voxel centre, point by point.

    Slow and impossible to get subtly wrong: index grids are built in
    (X, Y, Z), converted with the volume's own transform, then re-ordered to
    (Z, Y, X) before comparison.
    """
    i, j, k = (axis.ravel() + 0.5 for axis in bbox_axes(box)[::-1])
    grid = np.stack(np.meshgrid(i, j, k, indexing="ij"), axis=-1)
    grid = grid.transpose(2, 1, 0, 3)               # -> (Z, Y, X, 3)

    distance = ((volume.voxel_to_patient(grid.reshape(-1, 3))
                 - np.asarray(plane.point)) @ np.asarray(plane.normal))
    return distance.reshape(grid.shape[:3])


def volume_with_liver(spacing=SPACING, origin=ORIGIN, direction=None):
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=spacing,
                     origin=origin,
                     direction=IDENTITY_3X3 if direction is None else direction)
    return ct, box_mask(SHAPE, 2, 9, 3, 12, 4, 15)



# ------------------------------------------------------------------ classification
def test_axis_plane_splits_a_box_in_two_halves():
    ct, liver = volume_with_liver()
    box = liver_bounding_box(liver)
    plane = CuttingPlane(point=ct.voxel_to_patient((10.0, 8.0, 6.0)),
                         normal=(1, 0, 0))

    removed = plane.removes(ct, box)

    # X index >= 10 is on the positive side; the crop starts at index 4.
    assert removed[:, :, 6:].all()          # 6 = 10 - box[4]
    assert not removed[:, :, :6].any()


def test_removal_matches_the_obvious_reference_implementation():
    for direction in (IDENTITY_3X3, rotated_direction(35.0, "z"),
                      rotated_direction(-20.0, "x")):
        ct, liver = volume_with_liver(direction=direction)
        box = liver_bounding_box(liver)
        plane = CuttingPlane(point=ct.voxel_to_patient((8.5, 7.5, 5.5)),
                             normal=(0.4, -0.7, 0.4))
        reference = reference_distances(ct, plane, box)

        # Voxels that land exactly on the surface differ by rounding noise
        # between the two orderings, so they are checked separately.
        decisive = np.abs(reference) > 1e-6
        assert np.array_equal(plane.removes(ct, box)[decisive],
                              (reference[decisive] > 0)), direction


def test_signed_distance_field_is_linear_in_mm_not_voxels():
    """Anisotropic spacing: one step along Z counts 3 mm, one along X 1 mm."""
    ct, liver = volume_with_liver()
    box = liver_bounding_box(liver)
    along_z = CuttingPlane(point=ct.voxel_to_patient((0.0, 0.0, 0.0)),
                           normal=(0, 0, 1))
    along_x = CuttingPlane(point=ct.voxel_to_patient((0.0, 0.0, 0.0)),
                           normal=(1, 0, 0))

    z_distances = along_z.signed_distance_mm(ct, box)
    x_distances = along_x.signed_distance_mm(ct, box)

    assert z_distances[1, 0, 0] - z_distances[0, 0, 0] == pytest.approx(SPACING[2],
                                                                       abs=1e-4)
    assert z_distances[0, 0, 1] == z_distances[0, 0, 0]      # in-plane: no change
    assert x_distances[0, 0, 1] - x_distances[0, 0, 0] == pytest.approx(SPACING[0],
                                                                        abs=1e-4)
    assert x_distances[0, 1, 0] == x_distances[0, 0, 0]


def test_signed_distance_matches_reference_on_oblique_grid():
    ct, liver = volume_with_liver(spacing=(0.8, 1.7, 2.4),
                                  origin=(12.0, -3.0, 40.0),
                                  direction=rotated_direction(50.0, "y"))
    box = liver_bounding_box(liver)
    plane = CuttingPlane(point=(3.0, -2.0, 45.0), normal=(0.2, 0.5, -0.84))

    distances = plane.signed_distance_mm(ct, box)

    assert np.allclose(distances, reference_distances(ct, plane, box), atol=1e-3)


def test_plane_on_the_liver_border_removes_everything_or_nothing():
    ct, liver = volume_with_liver()
    box = liver_bounding_box(liver)
    behind = CuttingPlane(point=ct.voxel_to_patient((0.0, 0.0, 0.0)),
                          normal=(1, 0, 0))
    ahead = CuttingPlane(point=ct.voxel_to_patient((box[5] + 2.0, 0.0, 0.0)),
                         normal=(1, 0, 0))

    assert behind.removes(ct, box).all()
    assert not ahead.removes(ct, box).any()


# ------------------------------------------------------------------ partition
def test_partition_is_disjoint_and_covers_the_liver():
    ct, liver = volume_with_liver()
    plane = CuttingPlane(point=ct.voxel_to_patient((9.0, 8.0, 6.0)),
                         normal=(0, 1, -0.3))

    resected, remaining, box = partition_liver(ct, liver, plane)
    liver_crop = crop_to_bbox(liver, box) > 0

    assert not np.any(resected & remaining)
    assert np.array_equal(resected | remaining, liver_crop)
    assert resected.any() and remaining.any()


def test_partition_leaves_the_input_mask_untouched():
    ct, liver = volume_with_liver()
    original = liver.copy()
    plane = CuttingPlane(point=(0.0, 0.0, 0.0), normal=(1, 1, 1))

    partition_liver(ct, liver, plane)

    assert np.array_equal(liver, original)


# ------------------------------------------------------------------ editing
def test_translating_moves_the_plane_along_its_normal():
    plane = CuttingPlane(point=(0.0, 0.0, 0.0), normal=(0, 0, 1))

    moved = plane.translated(12.5)

    assert np.allclose(moved.point, (0.0, 0.0, 12.5))
    assert plane.point == (0.0, 0.0, 0.0)          # the original is unchanged


def test_rotating_keeps_the_point_and_turns_the_normal():
    plane = CuttingPlane(point=(1.0, 2.0, 3.0), normal=(0, 0, 1))

    turned = plane.rotated((1, 0, 0), 90.0)

    assert turned.point == plane.point
    assert np.allclose(turned.normal, (0, -1.0, 0.0), atol=1e-6)


def test_normal_is_normalised_so_distances_stay_millimetres():
    long_normal = CuttingPlane(point=(0, 0, 0), normal=(0, 0, 50))
    unit_normal = CuttingPlane(point=(0, 0, 0), normal=(0, 0, 1))

    assert np.allclose(long_normal.normal, unit_normal.normal)


def test_parameters_round_trip_and_are_finite():
    plane = CuttingPlane(point=(1.5, -2.5, 3.0), normal=(0.2, 0.8, -0.1))

    clone = CuttingPlane.from_parameters(plane.parameters())

    assert clone.point == pytest.approx(plane.point)
    assert clone.normal == pytest.approx(plane.normal)


@pytest.mark.parametrize("point,normal", [
    ((0, 0, 0), (0, 0, 0)),
    ((0, 0, float("nan")), (0, 0, 1)),
    ((0, 0), (0, 0, 1)),
])
def test_impossible_planes_are_refused(point, normal):
    with pytest.raises(ValueError):
        CuttingPlane(point=point, normal=normal)


# ------------------------------------------------------------------ presets
def test_through_liver_centre_starts_at_the_organ():
    ct, liver = volume_with_liver()

    for axis, normal in AXIS_NORMALS.items():
        plane = CuttingPlane.through_liver_centre(ct, liver, axis=axis)
        assert np.allclose(plane.normal, normal)
        # The centre of the liver bounding box is on the plane: distance ~ 0
        # for the two in-plane axes and symmetric for the cut axis.
        removed = plane.removes(ct, liver_bounding_box(liver))
        assert removed.mean() == pytest.approx(0.5, abs=0.06)


def test_offset_slides_the_plane_into_the_liver():
    ct, liver = volume_with_liver()
    box = liver_bounding_box(liver)
    centred = CuttingPlane.through_liver_centre(ct, liver, axis="axial")
    pushed = CuttingPlane.through_liver_centre(ct, liver, axis="axial",
                                               offset_mm=6.0)

    assert pushed.removes(ct, box).sum() < centred.removes(ct, box).sum()


def test_empty_liver_has_no_centre():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16))
    empty = np.zeros(SHAPE, dtype=np.uint8)

    with pytest.raises(ValueError, match="empty"):
        CuttingPlane.through_liver_centre(ct, empty)
    with pytest.raises(ValueError, match="empty"):
        liver_bounding_box(empty)


def test_unknown_axis_is_reported():
    ct, liver = volume_with_liver()

    with pytest.raises(ValueError, match="axial"):
        CuttingPlane.through_liver_centre(ct, liver, axis="diagonal")


# ------------------------------------------------------------------ frames
def test_in_plane_axes_span_the_plane():
    for normal in [(0, 0, 1), (1, 0, 0), (0.3, -0.6, 0.75), (1, 1, 1)]:
        u, v = in_plane_axes(normal)
        n = np.asarray(normal, dtype=float) / np.linalg.norm(normal)

        assert np.linalg.norm(u) == pytest.approx(1.0)
        assert np.linalg.norm(v) == pytest.approx(1.0)
        assert abs(np.dot(u, v)) < 1e-9
        assert abs(np.dot(u, n)) < 1e-9
        assert abs(np.dot(v, n)) < 1e-9


def test_voxels_exactly_on_the_plane_stay_with_the_remnant():
    """The side a surface voxel belongs to is a documented convention."""
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16))
    liver = box_mask(SHAPE, 2, 9, 3, 12, 4, 15)
    plane = CuttingPlane(point=ct.voxel_to_patient((5.5, 5.5, 5.5)), normal=(1, 0, 0))
    box = liver_bounding_box(liver)

    distances = plane.signed_distance_mm(ct, box)
    on_plane = distances == 0.0

    assert on_plane.any()
    assert not plane.removes(ct, box)[on_plane].any()
