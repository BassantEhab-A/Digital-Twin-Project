"""Tests for plane-based resection (vtkPlane + vtkClipClosedSurface)."""
import numpy as np
import pytest

from src.core.medical_volume import MedicalVolume
from src.mesh_module import SurfaceOptions, build_surface_from_volume, prepare_mask_volume
from src.mesh_module.validation import _points
from src.resection_module import (PRESETS, CutPlane, VoxelVolumeCalculator, assess_remnant,
                                  controls_from_plane, export_resection, plane_from_controls,
                                  resect)
from tests.test_mesh import GEOMETRIES, _liver_phantom, _volume


@pytest.fixture(scope="module")
def liver():
    vol = prepare_mask_volume(_volume(_liver_phantom(), GEOMETRIES["oblique_25deg"]), True)
    surface = build_surface_from_volume(vol, SurfaceOptions())
    return vol, surface, VoxelVolumeCalculator(vol)


def _ball(radius=30, n=80, spacing=(1.0, 1.0, 1.0)):
    z, y, x = np.mgrid[:n, :n, :n]
    c = (n - 1) / 2
    data = (((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) < radius ** 2).astype(np.uint8)
    return MedicalVolume(data, spacing, (0.0, 0.0, 0.0), tuple(np.eye(3).ravel()))


def test_both_pieces_closed_and_volumes_add_up(liver):
    vol, surface, voxels = liver
    plane = plane_from_controls("sagittal", voxels.center, offset_mm=10, tilt_u_deg=15)
    r = resect(surface, plane, voxels)
    assert r.retained_closed and r.removed_closed
    full = r.retained_mesh_ml + r.removed_mesh_ml
    assert abs(r.retained_ml + r.removed_ml - r.total_ml) < 1e-6
    # mesh and voxel volumes agree
    assert abs(full - r.total_ml) / r.total_ml < 0.01
    assert abs(r.mesh_voxel_rel_diff) < 0.01


def test_sides_follow_the_convention(liver):
    """Normal points toward the REMOVED part."""
    _, surface, voxels = liver
    plane = CutPlane.make(voxels.center, (-1, 0, 0))     # remove patient right (-X)
    r = resect(surface, plane, voxels)
    assert _points(r.removed)[:, 0].max() <= voxels.center[0] + 1e-3
    assert _points(r.retained)[:, 0].min() >= voxels.center[0] - 1e-3


def test_flip_swaps_parts(liver):
    _, surface, voxels = liver
    a = resect(surface, plane_from_controls("coronal", voxels.center, 5), voxels)
    b = resect(surface, plane_from_controls("coronal", voxels.center, 5, flip=True), voxels)
    assert a.retained_ml == pytest.approx(b.removed_ml)
    assert a.retained_mesh_ml == pytest.approx(b.removed_mesh_ml, rel=1e-6)


def test_half_ball():
    ball = _ball()
    surface = build_surface_from_volume(ball)
    voxels = VoxelVolumeCalculator(ball)
    r = resect(surface, CutPlane.make(voxels.center, (0, 0, 1)), voxels)
    assert r.remnant_fraction == pytest.approx(0.5, abs=0.01)
    assert r.retained_mesh_ml == pytest.approx(r.removed_mesh_ml, rel=0.01)
    exact_ml = 4 / 3 * np.pi * 30 ** 3 / 1000
    assert r.retained_mesh_ml + r.removed_mesh_ml == pytest.approx(exact_ml, rel=0.02)


def test_plane_outside_liver(liver):
    _, surface, voxels = liver
    lo, hi = voxels.extent_along(PRESETS["axial"]["normal"])
    r = resect(surface, plane_from_controls("axial", voxels.center, hi + 20), voxels)
    assert r.removed.GetNumberOfPoints() == 0 and r.removed_ml == 0
    assert r.remnant_fraction == 1.0 and r.retained_closed


def test_tumor_is_excluded_from_functional_volume():
    ball = _ball()
    tumor = np.zeros_like(ball.voxel_data)
    tumor[40:50, 40:50, 40:50] = 1
    tv = MedicalVolume(tumor, ball.spacing, ball.origin, ball.direction)
    with_t = VoxelVolumeCalculator(ball, tv)
    without = VoxelVolumeCalculator(ball)
    assert with_t.tumor_excluded
    assert without.total_ml - with_t.total_ml == pytest.approx(1.0)     # 1000 voxels x 1 mm3


@pytest.mark.parametrize("preset", PRESETS)
def test_controls_round_trip(preset, liver):
    _, _, voxels = liver
    for flip in (False, True):
        plane = plane_from_controls(preset, voxels.center, 12.5, -20, 33, flip=flip)
        off, a, b = controls_from_plane(preset, voxels.center, plane, flip=flip)
        assert (off, a, b) == pytest.approx((12.5, -20, 33), abs=1e-6)


def test_safety_levels():
    assert assess_remnant(0.20, 25).level == "unsafe"
    assert assess_remnant(0.27, 25).level == "borderline"
    assert assess_remnant(0.45, 25, "EXPECTED").level == "safe"
    for vessels in (None, "UNKNOWN", "WARNING", "CRITICAL"):         # volume is not enough
        safety = assess_remnant(0.45, 25, vessels)
        assert safety.level == "volume_only" and "SAFE" not in safety.message
    assert assess_remnant(0.35, 40).level == "unsafe"


def test_export(tmp_path, liver):
    _, surface, voxels = liver
    r = resect(surface, plane_from_controls("sagittal", voxels.center), voxels)
    written = export_resection(r, tmp_path, assess_remnant(r.remnant_fraction, 25), "normal")
    for name in ("remnant.vtp", "remnant.stl", "resected.vtp", "resected.stl",
                 "resection_report.json"):
        assert name in written and written[name].exists()
