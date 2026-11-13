"""Stage 2 - signed Maurer distance maps.

Checks the three properties the plan names: the sign convention, distances in
physical millimetres under anisotropic spacing, and multi-channel composition
with absent structures skipped.
"""
import numpy as np
import pytest

from src.resection_module.distance_maps import (
    CHANNEL_HEPATIC_VEINS,
    CHANNEL_ORDER,
    CHANNEL_PARENCHYMA,
    CHANNEL_PORTAL_VEINS,
    CHANNEL_TUMOR,
    compute_distance_maps,
    signed_maurer_distance_mm,
)
from src.resection_module.geometry import with_voxel_data
from synthetic import box_mask, make_volume

SHAPE = (20, 20, 20)
SPACING = (1.0, 2.0, 3.0)          # X, Y, Z - deliberately unequal


def liver_and_lesions():
    """A CT with a liver box, a tumour box and two vessel boxes."""
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING)
    liver = box_mask(SHAPE, 2, 17, 2, 17, 2, 17)
    tumor = box_mask(SHAPE, 6, 10, 6, 10, 6, 10)
    hepatic = box_mask(SHAPE, 2, 17, 2, 4, 2, 17)
    portal = box_mask(SHAPE, 15, 17, 2, 17, 2, 4)
    masks = {
        "liver": with_voxel_data(ct, liver),
        "liver_tumor": with_voxel_data(ct, tumor),
        "liver_vessels": with_voxel_data(ct, hepatic),
        "portal_vein_and_splenic_vein": with_voxel_data(ct, portal),
    }
    return ct, masks, (liver, tumor, hepatic, portal)


# ------------------------------------------------------------------ sign
def test_inside_is_negative_and_outside_is_positive():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING)
    tumor = box_mask(SHAPE, 6, 10, 6, 10, 6, 10)
    volume = with_voxel_data(ct, tumor)

    distance = signed_maurer_distance_mm(volume)

    assert distance[8, 8, 8] < 0.0        # centre of the tumour
    assert distance[0, 0, 0] > 0.0        # far outside it
    assert distance[6, 6, 6] == pytest.approx(0.0)   # first foreground voxel


def test_parenchyma_map_is_negative_inside_the_liver():
    ct, masks, _ = liver_and_lesions()
    maps = compute_distance_maps(ct, masks)

    assert np.all(maps.distances(CHANNEL_PARENCHYMA)[10, 10, 10] <= 0.0)


# ------------------------------------------------------------------ physical mm
def test_distances_use_spacing_not_voxel_counts():
    """Moving away along an axis by 2 voxels costs 2 / 4 / 6 mm per axis."""
    ct, masks, (_, tumor, _, _) = liver_and_lesions()
    maps = compute_distance_maps(ct, masks)

    distances = maps.distances(CHANNEL_TUMOR)
    expected = {
        (8, 8, 12): 2 * SPACING[0],    # +X voxels, 1.0 mm each
        (8, 12, 8): 2 * SPACING[1],    # +Y voxels, 2.0 mm each
        (12, 8, 8): 2 * SPACING[2],    # +Z voxels, 3.0 mm each
    }
    for (k, j, i), millimetres in expected.items():
        assert distances[k, j, i] == pytest.approx(millimetres, abs=0.02)


def test_distance_is_symmetric_about_the_object():
    ct, masks, _ = liver_and_lesions()
    maps = compute_distance_maps(ct, masks)
    distances = maps.distances(CHANNEL_TUMOR)

    inside = distances[8, 8, 7]      # one voxel inside the tumour face
    outside = distances[8, 8, 5]     # one voxel outside it
    assert inside == pytest.approx(-outside, abs=0.01)


# ------------------------------------------------------------------ channels
def test_channel_order_is_kept_and_absent_structures_are_skipped():
    ct, masks, _ = liver_and_lesions()
    maps = compute_distance_maps(ct, masks)

    assert maps.channel_names == CHANNEL_ORDER
    stack = maps.stack()
    assert stack.shape[0] == len(CHANNEL_ORDER)
    assert np.array_equal(stack[CHANNEL_ORDER.index(CHANNEL_TUMOR)],
                          maps.distances(CHANNEL_TUMOR))

    del masks["liver_tumor"]
    del masks["portal_vein_and_splenic_vein"]
    reduced = compute_distance_maps(ct, masks)

    assert reduced.channel_names == (CHANNEL_PARENCHYMA, CHANNEL_HEPATIC_VEINS)
    assert not reduced.has(CHANNEL_TUMOR)
    with pytest.raises(KeyError, match="tumor"):
        reduced.distances(CHANNEL_TUMOR)


def test_empty_segmentation_counts_as_absent():
    ct, masks, _ = liver_and_lesions()
    masks["liver_tumor"] = with_voxel_data(ct, np.zeros(SHAPE, dtype=np.uint8))

    maps = compute_distance_maps(ct, masks)

    assert not maps.has(CHANNEL_TUMOR)


def test_liver_is_required():
    ct, masks, _ = liver_and_lesions()
    del masks["liver"]

    with pytest.raises(ValueError, match="liver"):
        compute_distance_maps(ct, masks)


def test_mask_from_another_grid_is_refused():
    ct, masks, _ = liver_and_lesions()
    masks["liver_tumor"] = make_volume(masks["liver_tumor"].voxel_data,
                                       spacing=(2.0, 2.0, 2.0))

    with pytest.raises(ValueError, match="liver_tumor"):
        compute_distance_maps(ct, masks)


# ------------------------------------------------------------------ sampling
def test_distance_at_a_patient_point_matches_the_voxel_it_falls_in():
    ct, masks, _ = liver_and_lesions()
    maps = compute_distance_maps(ct, masks)
    tumour_centre_index = (8, 8, 8)      # (i, j, k)

    point = ct.voxel_to_patient(np.add(tumour_centre_index, 0.5))
    sampled = maps.distance_at_point(CHANNEL_TUMOR, point)
    stored = maps.distances(CHANNEL_TUMOR)[8, 8, 8]

    assert sampled == pytest.approx(stored, abs=0.01)
    assert sampled < 0.0


def test_points_outside_the_map_grid_read_as_missing():
    ct, masks, _ = liver_and_lesions()
    maps = compute_distance_maps(ct, masks)

    far = np.asarray(ct.origin) - 1000.0
    assert np.isnan(maps.distance_at_point(CHANNEL_TUMOR, far))


def test_within_surface_distance_selects_a_shell():
    ct, masks, _ = liver_and_lesions()
    maps = compute_distance_maps(ct, masks)

    shell = maps.within_surface_distance(CHANNEL_TUMOR, 2.0)

    assert shell[8, 8, 8]                       # inside the tumour
    assert not shell[8, 8, 17]                  # 5 mm of X away
    assert np.any(shell & (maps.crop(masks["liver"].voxel_data) > 0))


# ------------------------------------------------------------------ grids
def test_maps_are_measured_on_the_liver_neighbourhood_not_the_whole_ct():
    ct, masks, (liver, _, _, _) = liver_and_lesions()
    maps = compute_distance_maps(ct, masks, margin_mm=6.0)

    z0, z1, y0, y1, x0, x1 = maps.bbox
    margin_x = int(np.ceil(6.0 / SPACING[0]))
    assert x0 == max(0, 2 - margin_x) and x1 == min(19, 17 + margin_x)
    assert maps.geometry.voxel_data.shape == (z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1)

    # The cropped grid still points at the same anatomy as the CT.
    assert np.allclose(maps.geometry.origin, ct.voxel_to_patient((x0, y0, z0)))
    assert np.allclose(maps.geometry.spacing, ct.spacing)
    assert np.allclose(maps.geometry.direction, ct.direction)
    assert maps.distances(CHANNEL_PARENCHYMA).dtype == np.float32


def test_downsampling_halves_resolution_and_keeps_millimetres():
    ct, masks, _ = liver_and_lesions()
    full = compute_distance_maps(ct, masks)
    half = compute_distance_maps(ct, masks, spacing_scale=2.0)

    assert np.allclose(half.geometry.spacing,
                       tuple(s * 2 for s in full.geometry.spacing))
    assert half.geometry.voxel_data.shape == tuple(
        int(round(n / 2)) for n in full.geometry.voxel_data.shape)
    assert np.allclose(half.geometry.origin, full.geometry.origin)

    # Same physical location, same distance within two coarse voxels.
    centre = ct.voxel_to_patient((8.5, 8.5, 8.5))
    assert half.distance_at_point(CHANNEL_TUMOR, centre) == pytest.approx(
        full.distance_at_point(CHANNEL_TUMOR, centre), abs=6.0)


def test_a_map_with_an_oblique_ct_stays_on_the_ct_grid():
    from synthetic import rotated_direction

    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING,
                     origin=(-15.0, 8.0, 3.0),
                     direction=rotated_direction(30.0, "z"))
    masks = {"liver": with_voxel_data(ct, box_mask(SHAPE, 4, 15, 4, 15, 4, 15))}

    maps = compute_distance_maps(ct, masks)

    corner_patient = maps.geometry.voxel_to_patient((0, 0, 0))
    assert corner_patient == pytest.approx(
        ct.voxel_to_patient((maps.bbox[4], maps.bbox[2], maps.bbox[0])), abs=1e-6)


def test_distance_maps_container_rejects_an_unknown_channel_read():
    ct, masks, _ = liver_and_lesions()
    maps = compute_distance_maps(ct, masks)

    with pytest.raises(KeyError, match="available channels"):
        maps.distances(CHANNEL_PORTAL_VEINS + "_missing")
