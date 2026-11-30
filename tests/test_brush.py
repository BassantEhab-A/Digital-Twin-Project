"""Tests for the 3D brush (core) and the vessel / tumour analysis."""
import numpy as np
import pytest
import vtk

from src.core.medical_volume import MedicalVolume
from src.mesh_module import SurfaceOptions, build_surface_from_volume, prepare_mask_volume
from src.resection_module import (CUT, RESTORE, BrushSession, Stroke, analyze_vessels,
                                  densify_samples, finalize_brush)
from src.resection_module.brush import capsule_contains, mask_digest
from src.resection_module.freehand import SurfaceRayCaster, display_ray
from tests.test_mesh import GEOMETRIES, _liver_phantom, _volume

VIEWS = {"anterior": (0, -1, 0), "right": (-1, 0, 0), "superior": (0, 0, 1),
         "oblique": (-0.6, -0.6, 0.5)}


@pytest.fixture(scope="module")
def case():
    liver = _volume(_liver_phantom(), GEOMETRIES["oblique_25deg"])
    surface = build_surface_from_volume(prepare_mask_volume(liver, True), SurfaceOptions())
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(600, 600)
    renderer = vtk.vtkRenderer()
    window.AddRenderer(renderer)
    renderer._window = window
    return liver, surface, SurfaceRayCaster(surface), renderer


def _stroke(case, view, mode=CUT, radius=6.0, depth=6.0, n=25):
    _, surface, caster, ren = case
    c = np.array(surface.GetCenter())
    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(*c)
    cam.SetPosition(*(c + 400 * np.asarray(view, float)))
    cam.SetViewUp(*((0, 1, 0) if abs(view[2]) > 0.9 else (0, 0, 1)))
    ren.ResetCamera(surface.GetBounds())
    pts, dirs = [], []
    for i in range(n):
        near, far = display_ray(ren, 260 + 3 * i, 300 + 6 * np.sin(i / 4))
        hit = caster.cast(near, far)
        if hit is not None:
            pts.append(hit)
            dirs.append((far - near) / np.linalg.norm(far - near))
    p, d = densify_samples(pts, dirs, radius)
    return Stroke(mode, p, d, radius, depth)


def _world(liver):
    from src.mesh_module.surface import index_to_world_matrix
    zyx = np.argwhere(liver.voxel_data > 0)
    m = index_to_world_matrix(liver.spacing, liver.origin, liver.direction)
    return zyx, zyx[:, ::-1] @ m[:3, :3].T + m[:3, 3]


@pytest.mark.parametrize("view", VIEWS)
def test_cut_from_any_view_matches_exact_geometry(case, view):
    liver = case[0]
    session = BrushSession(liver, liver)
    stroke = _stroke(case, VIEWS[view])
    assert len(stroke.points) > 5
    assert session.apply(stroke) > 0
    zyx, world = _world(liver)
    exact = capsule_contains(world, stroke)
    assert np.array_equal(session.removed[tuple(zyx.T)], exact)
    assert not (session.removed & ~(liver.voxel_data > 0)).any()     # only liver voxels


def test_samples_overlap():
    pts = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0]], float)
    p, _ = densify_samples(pts, np.tile([0, 0, 1.0], (3, 1)), radius_mm=4.0)
    assert np.linalg.norm(np.diff(p, axis=0), axis=1).max() <= 0.4 * 4.0 + 1e-9


def test_undo_redo_restore_reset(case):
    liver = case[0]
    digest = mask_digest(liver.voxel_data)
    s = BrushSession(liver, liver)
    states = [s.removed.copy()]
    for view in ("anterior", "right", "superior"):
        s.apply(_stroke(case, VIEWS[view]))
        states.append(s.removed.copy())
    restored = s.apply(_stroke(case, VIEWS["superior"], RESTORE, radius=4.0))
    assert restored > 0 and s.removed.sum() < states[-1].sum()
    states.append(s.removed.copy())
    for k in range(4, 0, -1):                                   # undo everything
        assert s.undo() and np.array_equal(s.removed, states[k - 1])
    assert not s.undo()
    for k in range(1, 5):                                       # redo everything
        assert s.redo() and np.array_equal(s.removed, states[k])
    s.undo()
    s.apply(_stroke(case, VIEWS["oblique"]))                    # new stroke clears redo
    assert not s.redo_stack
    zyx, world = _world(liver)
    assert np.array_equal(s.removed_at(world), s.removed[tuple(zyx.T)])   # replay check
    s.reset()
    assert not s.removed.any() and not s.history and not s.redo_stack
    assert mask_digest(liver.voxel_data) == digest and s.original_unchanged(liver)


def test_finalize_validated_and_original_unchanged(case):
    liver, surface = case[0], case[1]
    before = liver.voxel_data.copy()
    s = BrushSession(liver, liver)
    for view in ("anterior", "oblique"):
        s.apply(_stroke(case, VIEWS[view]))
    result = finalize_brush(s, surface, liver)
    rep = result.validation
    assert rep.passed, rep.messages
    assert rep.checks["original_segmentation_unchanged"]
    assert rep.checks["state_matches_stroke_replay"]
    assert rep.checks["masks_partition_original_exactly"]
    assert np.array_equal(before, liver.voxel_data)
    assert result.retained_closed and result.removed_closed
    # mesh and voxel results consistent
    assert rep.values["removed_mesh_vs_mask_dice"] > 0.9
    assert abs(rep.values["mesh_conservation_rel"]) < 0.02
    assert np.array_equal(result.removed_mask.voxel_data.astype(bool), s.removed)


def test_refuses_mask_off_ct_grid(case):
    liver = case[0]
    ct = MedicalVolume(liver.voxel_data, liver.spacing,
                       (liver.origin[0] + 1.0, *liver.origin[1:]), liver.direction)
    with pytest.raises(ValueError, match="Refusing to resample"):
        BrushSession(liver, ct)


# ---------------------------------------------------------------- vessels
def _tube_case(spacing, r_mm, tilt_deg=0.0):
    shape = (90, 110, 160)
    z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]]
    p = np.stack([x * spacing[0], y * spacing[1], z * spacing[2]], -1)
    c = np.array([80 * spacing[0], 55 * spacing[1], 45 * spacing[2]])
    a = np.deg2rad(tilt_deg)
    axis = np.array([np.cos(a), np.sin(a), 0.0])
    rel = p - c
    along = rel @ axis
    vessel = np.linalg.norm(rel - along[..., None] * axis, axis=-1) <= r_mm
    tumor = np.linalg.norm(p - (c + [20.0, 0, 0]), axis=-1) < 6.0
    removed = x >= 80
    eye = tuple(np.eye(3).ravel())
    mk = lambda arr: MedicalVolume(arr.astype(np.uint8), spacing, (0.0, 0.0, 0.0), eye)
    true_margin = (c[0] + 14.0) - 79.5 * spacing[0]
    return mk(removed), mk(~removed), mk(vessel), mk(tumor), true_margin


@pytest.mark.parametrize("spacing, r_mm, tilt, tol", [
    ((1.0, 1.0, 1.0), 4.0, 0, 0.5),
    ((0.5, 0.5, 0.5), 4.0, 30, 0.6),
    ((0.8, 0.8, 1.6), 12.0, 30, 1.0),
    ((0.74, 0.74, 2.5), 3.0, 35, 1.0),
])
def test_vessel_calibre_and_margin(spacing, r_mm, tilt, tol):
    removed, remnant, vessel, tumor, true_margin = _tube_case(spacing, r_mm, tilt)
    out = analyze_vessels(removed, remnant, {"liver_vessels": vessel}, tumor)
    v = out["vessels"]["liver_vessels"]
    assert v["n_transections"] == 1
    assert v["largest_transection_mm"] == pytest.approx(2 * r_mm, abs=tol)
    assert v["newly_disconnected_ml"] == 0.0
    t = out["tumor"]
    assert t["fully_removed"] and t["removed_percent"] == pytest.approx(100.0)
    assert t["min_margin_mm"] == pytest.approx(true_margin, abs=max(spacing) + 0.1)


def test_disconnected_vessel_detected():
    spacing = (1.0, 1.0, 1.0)
    shape = (40, 40, 120)
    z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]]
    vessel = ((y - 20) ** 2 + (z - 20) ** 2 <= 9) & (x < 110)
    vessel |= ((y - 20) ** 2 + (z - 20) ** 2 <= 25) & (x < 40)              # trunk is bigger
    removed = (x >= 60) & (x < 70)                                          # cut through the middle
    eye = tuple(np.eye(3).ravel())
    mk = lambda arr: MedicalVolume(arr.astype(np.uint8), spacing, (0.0, 0.0, 0.0), eye)
    v = analyze_vessels(mk(removed), mk(~removed), {"liver_vessels": mk(vessel)})["vessels"]["liver_vessels"]
    assert v["n_transections"] == 2                                         # both cut faces
    assert v["newly_disconnected_ml"] == pytest.approx(40 * (vessel[:, :, 70]).sum() / 1000.0)
