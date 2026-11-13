"""Stage 1 - anatomical masks and physical geometry are trusted.

Covers the validation rows of the plan: geometry preservation (origin,
spacing, direction survive conversion and resampling), mask alignment and the
axis order of (Z, Y, X) arrays versus (X, Y, Z) geometry.
"""
import numpy as np
import pytest

from src.core.medical_volume import geometry_mismatch, same_geometry
from src.resection_module.geometry import (
    bbox_slices,
    bounding_box,
    crop_to_bbox,
    place_in_bbox,
    require_aligned_masks,
    resample_volume,
    with_voxel_data,
)
from synthetic import IDENTITY_3X3, box_mask, make_volume, rotated_direction


# ------------------------------------------------------------------ conversions
def test_identity_geometry_maps_index_to_spacing_units():
    volume = make_volume(np.zeros((4, 4, 4), dtype=np.uint8), spacing=(2.0, 3.0, 5.0))

    assert np.allclose(volume.voxel_to_patient((1, 0, 0)), (2.0, 0.0, 0.0))
    assert np.allclose(volume.voxel_to_patient((0, 1, 0)), (0.0, 3.0, 0.0))
    assert np.allclose(volume.voxel_to_patient((0, 0, 1)), (0.0, 0.0, 5.0))


def test_origin_shifts_every_voxel():
    volume = make_volume(np.zeros((4, 4, 4), dtype=np.uint8),
                         spacing=(1.0, 1.0, 1.0), origin=(-10.0, 5.0, 2.5))

    assert np.allclose(volume.voxel_to_patient((2, 1, 0)), (-8.0, 6.0, 2.5))


def test_anisotropic_spacing_and_direction_are_both_applied():
    """A 90 degree rotation about Z must swap the X and Y axes, not the array."""
    volume = make_volume(np.zeros((4, 4, 4), dtype=np.uint8),
                         spacing=(1.0, 2.0, 3.0), origin=(0.0, 0.0, 0.0),
                         direction=rotated_direction(90.0, "z"))

    # +X index now points along patient +Y, and it is still 1 mm per voxel.
    assert np.allclose(volume.voxel_to_patient((1, 0, 0)), (0.0, 1.0, 0.0), atol=1e-9)
    # +Y index points along patient -X, 2 mm per voxel.
    assert np.allclose(volume.voxel_to_patient((0, 1, 0)), (-2.0, 0.0, 0.0), atol=1e-9)


@pytest.mark.parametrize("direction", [
    IDENTITY_3X3,
    rotated_direction(37.0, "z"),
    rotated_direction(-24.0, "y"),
    rotated_direction(11.0, "x"),
])
def test_voxel_patient_round_trip(direction):
    volume = make_volume(np.zeros((6, 7, 8), dtype=np.uint8),
                         spacing=(0.7, 0.8, 3.0), origin=(12.0, -34.5, 6.0),
                         direction=direction)
    index = np.array([[0, 0, 0], [7.5, 6.5, 3.5], [7.0, 0.0, 5.0]], dtype=float)

    back = volume.patient_to_voxel(volume.voxel_to_patient(index))

    assert np.allclose(back, index, atol=1e-9)


def test_array_axis_order_is_zyx_while_geometry_is_xyz():
    data = np.zeros((2, 3, 4), dtype=np.uint8)   # Z=2, Y=3, X=4
    volume = make_volume(data, spacing=(1.0, 2.0, 4.0))

    assert volume.voxel_data.shape == (2, 3, 4)
    assert volume.spacing_xyz == (1.0, 2.0, 4.0)
    assert volume.spacing_zyx == (4.0, 2.0, 1.0)
    assert np.allclose(volume.voxel_to_patient((3, 2, 1)), (3.0, 4.0, 4.0))


# ------------------------------------------------------------------ bounding box
def test_bounding_box_reports_inclusive_voxel_bounds():
    mask = box_mask((10, 10, 10), 2, 4, 3, 5, 6, 8)

    assert bounding_box(mask) == (2, 4, 3, 5, 6, 8)


def test_bounding_box_margin_is_clipped_to_the_array():
    mask = box_mask((10, 10, 10), 0, 1, 4, 5, 8, 9)

    assert bounding_box(mask, margin_voxels=3) == (0, 4, 1, 8, 5, 9)


def test_empty_mask_has_no_bounding_box():
    assert bounding_box(np.zeros((5, 5, 5), dtype=np.uint8)) is None


def test_crop_and_place_round_trip():
    mask = box_mask((10, 10, 10), 2, 4, 3, 5, 6, 8)
    box = bounding_box(mask)

    cropped = crop_to_bbox(mask, box)
    assert cropped.shape == tuple(hi - lo + 1 for lo, hi in
                                 ((box[0], box[1]), (box[2], box[3]), (box[4], box[5])))

    assert np.array_equal(place_in_bbox(cropped, box, mask.shape), mask)
    assert bbox_slices(box)[2] == slice(6, 9)


# ------------------------------------------------------------------ alignment
def test_mask_with_the_same_shape_but_other_spacing_is_rejected():
    reference = make_volume(np.zeros((8, 8, 8), dtype=np.uint8), spacing=(1.0, 1.0, 1.0))
    other = make_volume(np.zeros((8, 8, 8), dtype=np.uint8), spacing=(2.0, 1.0, 1.0))

    assert not same_geometry(reference, other)
    assert "spacing" in geometry_mismatch(reference, other, "liver")
    with pytest.raises(ValueError, match="liver"):
        require_aligned_masks(reference, {"liver": other})


def test_aligned_masks_pass_validation():
    reference = make_volume(np.zeros((8, 8, 8), dtype=np.uint8),
                            spacing=(1.0, 1.0, 1.0), origin=(1.0, 2.0, 3.0))
    mask = with_voxel_data(reference, np.ones((8, 8, 8), dtype=np.uint8))

    require_aligned_masks(reference, {"liver": mask})
    assert geometry_mismatch(reference, mask) == ""


def test_shape_mismatch_is_reported_first():
    reference = make_volume(np.zeros((8, 8, 8), dtype=np.uint8))
    wrong_shape = make_volume(np.zeros((4, 4, 4), dtype=np.uint8))

    assert "shape" in geometry_mismatch(reference, wrong_shape)


# ------------------------------------------------------------------ resampling
def test_resample_keeps_the_physical_extent_and_origin():
    mask = box_mask((16, 16, 16), 0, 15, 0, 15, 0, 15)
    volume = make_volume(mask, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))

    half = resample_volume(volume, spacing_scale=2.0)

    assert half.voxel_data.shape == (8, 8, 8)
    assert np.allclose(half.spacing, (2.0, 2.0, 2.0))
    assert np.allclose(half.origin, volume.origin)
    # The last voxel still ends at 16 mm, so the anatomy did not drift.
    assert np.allclose(half.voxel_to_patient((8, 8, 8)), (16.0, 16.0, 16.0))


def test_label_resampling_stays_binary_with_nearest_neighbour():
    mask = box_mask((16, 16, 16), 4, 11, 4, 11, 4, 11)
    volume = make_volume(mask, spacing=(1.0, 1.0, 1.0))

    resampled = resample_volume(volume, spacing_scale=1.6, nearest=True)

    assert set(np.unique(resampled.voxel_data)) <= {0, 1}


def test_scalar_resampling_keeps_intermediate_values():
    """A shifted scalar grid must blend across the step; a label grid may not."""
    data = np.zeros((16, 16, 16), dtype=np.float32)
    data[:, :, 8:] = 4.0
    volume = make_volume(data, spacing=(1.0, 1.0, 1.0))

    linear = resample_volume(volume, spacing_scale=1.5, nearest=False)

    assert np.any((linear.voxel_data > 0.0) & (linear.voxel_data < 4.0))


# ------------------------------------------------------------------ viewer mesh
def test_mesh_of_an_oblique_volume_sits_where_the_mask_does():
    """The mesh must carry the direction matrix, or the liver is mispositioned."""
    from src.gui.viewer.viewer_3d import build_mask_mesh, mask_bounds_mm

    mask = box_mask((12, 12, 12), 2, 9, 3, 8, 4, 7)
    volume = make_volume(mask, spacing=(1.5, 2.0, 3.0), origin=(-20.0, 5.0, 10.0),
                         direction=rotated_direction(90.0, "z"))

    bounds = mask_bounds_mm(volume, mask)
    mesh = build_mask_mesh(volume, mask)
    points = np.asarray(mesh.points)

    assert bounds is not None
    for axis in range(3):
        # Smoothing pulls the surface in slightly; one voxel of play is enough
        # to prove the direction matrix was applied without testing the
        # smoothing strength.
        assert points[:, axis].min() == pytest.approx(bounds[axis * 2], abs=3.0)
        assert points[:, axis].max() == pytest.approx(bounds[axis * 2 + 1], abs=3.0)


def test_empty_mask_gives_empty_mesh_and_no_bounds():
    from src.gui.viewer.viewer_3d import build_mask_mesh, mask_bounds_mm

    volume = make_volume(np.zeros((4, 4, 4), dtype=np.uint8))
    empty = np.zeros((4, 4, 4), dtype=np.uint8)

    assert mask_bounds_mm(volume, empty) is None
    assert build_mask_mesh(volume, empty).n_points == 0
