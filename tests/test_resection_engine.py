"""Stage 3 - the engine's end-to-end preview / confirm / cancel behaviour."""
import numpy as np
import pytest

from src.resection_module.cutting_plane import CuttingPlane
from src.resection_module.distance_maps import CHANNEL_PARENCHYMA
from src.resection_module.geometry import with_voxel_data
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_geometry import SplineCut
from synthetic import box_mask, make_volume

SHAPE = (14, 16, 16)


def case():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=(1.0, 1.5, 2.0),
                     origin=(0.0, -4.0, 6.0))
    masks = {
        "liver": with_voxel_data(ct, box_mask(SHAPE, 2, 11, 3, 12, 4, 13)),
        "liver_tumor": with_voxel_data(ct, box_mask(SHAPE, 6, 8, 7, 9, 8, 10)),
    }
    return ct, masks


def plane_through_centre(engine):
    return engine.suggest_plane(axis="coronal")


# ------------------------------------------------------------------ set-up
def test_engine_requires_a_liver_mask():
    ct, masks = case()
    del masks["liver"]

    with pytest.raises(ValueError, match="liver"):
        ResectionEngine(ct, masks)


def test_engine_refuses_a_volume_without_a_ct():
    with pytest.raises(ValueError, match="CT"):
        ResectionEngine(None, {})


def test_engine_refuses_masks_from_another_grid():
    ct, masks = case()
    masks["liver_tumor"] = make_volume(masks["liver_tumor"].voxel_data,
                                       spacing=(2.0, 2.0, 2.0))

    with pytest.raises(ValueError, match="liver_tumor"):
        ResectionEngine(ct, masks)


# ------------------------------------------------------------------ planning
def test_plan_partitions_the_liver_exactly():
    ct, masks = case()
    engine = ResectionEngine(ct, masks)
    liver_voxels = int(np.count_nonzero(engine.liver_mask.voxel_data))

    result = engine.plan(plane_through_centre(engine))

    assert result.partition_problems(engine.liver_mask.voxel_data) == []
    assert result.resected_voxels + result.remaining_voxels == liver_voxels
    assert result.resected.voxel_data.shape == SHAPE
    assert result.remaining.voxel_data.shape == SHAPE
    assert result.cut_label == "Flat plane"
    assert not result.confirmed


def test_plan_never_modifies_the_input_masks():
    ct, masks = case()
    engine = ResectionEngine(ct, masks)
    before = engine.liver_mask.voxel_data.copy()

    for offset in (-4.0, 0.0, 6.0):
        engine.plan(CuttingPlane(point=(0.0, offset, 0.0), normal=(0, 1, 0)))

    assert np.array_equal(engine.liver_mask.voxel_data, before)


def test_previewing_twice_gives_the_same_answer_as_previewing_once():
    ct, masks = case()
    engine = ResectionEngine(ct, masks)
    plane = plane_through_centre(engine)

    first = engine.plan(plane)
    second = engine.plan(plane)

    assert np.array_equal(first.resected.voxel_data, second.resected.voxel_data)
    assert np.array_equal(first.remaining.voxel_data, second.remaining.voxel_data)


def test_moving_the_plane_moves_tissue_from_one_half_to_the_other():
    ct, masks = case()
    engine = ResectionEngine(ct, masks)
    centred = engine.plan(plane_through_centre(engine))
    shifted = engine.plan(plane_through_centre(engine).translated(4.0))

    assert shifted.resected_voxels < centred.resected_voxels
    assert shifted.remaining_voxels > centred.remaining_voxels


def test_a_cut_outside_the_liver_is_reported_as_removing_nothing():
    ct, masks = case()
    engine = ResectionEngine(ct, masks)

    result = engine.plan(CuttingPlane(point=(0.0, 1e4, 0.0), normal=(0, 1, 0)))

    assert result.resected_voxels == 0
    assert any("no liver" in warning for warning in result.warnings)


def test_a_cut_beyond_the_liver_removes_it_all():
    ct, masks = case()
    engine = ResectionEngine(ct, masks)

    result = engine.plan(CuttingPlane(point=(0.0, 0.0, -1e4), normal=(0, 1, 0)))

    assert result.remaining_voxels == 0
    assert any("No liver remains" in warning for warning in result.warnings)


# ------------------------------------------------------------------ commit
def test_confirm_and_cancel_track_the_committed_plan():
    ct, masks = case()
    engine = ResectionEngine(ct, masks)

    preview = engine.plan(plane_through_centre(engine))
    assert engine.confirmed_result is None

    committed = engine.confirm(preview)
    assert committed.confirmed
    assert engine.confirmed_result is committed

    engine.cancel()
    assert engine.confirmed_result is None


def test_confirming_commits_the_geometry_the_preview_measured():
    """The accepted plan is the preview the user agreed to, not a re-derivation.

    `accepted_state` rebuilds the cumulative masks from the history, so if it
    disagreed with the preview's partition the user would confirm one cut and
    see another.
    """
    ct, masks = case()
    engine = ResectionEngine(ct, masks)
    preview = engine.plan(plane_through_centre(engine))

    engine.confirm(preview)
    state = engine.accepted_state()

    assert state is not None
    assert np.array_equal(state.resected.voxel_data > 0,
                          preview.resected.voxel_data > 0)
    assert np.array_equal(state.remaining.voxel_data > 0,
                          preview.remaining.voxel_data > 0)
    assert state.resected_voxels == preview.resected_voxels
    assert state.remaining_voxels == preview.remaining_voxels


@pytest.mark.parametrize("cut_kind", ["plane", "spline"])
def test_every_cut_kind_partitions_the_liver_the_pipeline_will_show(cut_kind):
    """Each method's Cut reaches the same partition and is measured (Phase 5 #7).

    The methods differ in geometry only: once the Cut exists, the engine's
    preview and confirm pipeline treats them alike, and every one of them must
    divide the liver exactly - no silent substitution with a flat plane.
    """
    ct, masks = case()
    engine = ResectionEngine(ct, masks)
    plane = plane_through_centre(engine)
    if cut_kind == "plane":
        cut = plane
    else:
        centre = np.asarray(plane.point, dtype=float)
        cut = SplineCut(
            normal=plane.normal_array,
            control_points=tuple(
                centre + 4.0 * np.asarray(radius, dtype=float) for radius in
                ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0))),
            sweep_mm=30.0)

    result = engine.plan(cut)

    liver_voxels = int(np.count_nonzero(engine.liver_mask.voxel_data))
    assert result.resected_voxels + result.remaining_voxels == liver_voxels
    assert result.partition_problems(engine.liver_mask.voxel_data) == []


# ------------------------------------------------------------------ distance maps
def test_distance_maps_are_reused_until_the_settings_change():
    ct, masks = case()
    engine = ResectionEngine(ct, masks)

    maps = engine.distance_maps()
    assert maps is engine.distance_maps()

    coarser = engine.distance_maps(spacing_scale=2.0)
    assert coarser is not maps
    assert engine.distance_maps(spacing_scale=2.0) is coarser
    assert np.allclose(coarser.geometry.spacing,
                       tuple(s * 2 for s in maps.geometry.spacing))


def test_distance_maps_measure_the_liver_itself():
    ct, masks = case()
    maps = ResectionEngine(ct, masks).distance_maps()
    parenchyma = maps.distances(CHANNEL_PARENCHYMA)
    liver_crop = maps.crop(masks["liver"].voxel_data) > 0

    assert parenchyma[liver_crop].max() <= 0.0     # inside the organ
    assert parenchyma[~liver_crop].min() > 0.0     # in the surrounding margin
