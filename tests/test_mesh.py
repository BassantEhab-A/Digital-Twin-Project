"""Tests for mask -> mesh (vtkFlyingEdges3D) and its validation.

Run from the project root:  python -m pytest tests -q
"""
import numpy as np
import pytest
import SimpleITK as sitk
import vtk

from src.core.medical_volume import MedicalVolume
from src.io.nifti_io import load_nifti
from src.mesh_module import (SurfaceOptions, build_surface, build_surface_from_volume,
                             prepare_mask_volume, validate_surface)
from scripts.build_mesh import main as cli_main


def _rot_z(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def _liver_phantom(shape=(70, 110, 120)):
    """Two overlapping ellipsoids (lobes) + a separate small blob (noise)."""
    z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]]
    m = ((x - 55) / 32) ** 2 + ((y - 55) / 38) ** 2 + ((z - 35) / 22) ** 2 < 1
    m |= ((x - 85) / 14) ** 2 + ((y - 50) / 15) ** 2 + ((z - 30) / 25) ** 2 < 1
    m |= ((x - 10) / 3) ** 2 + ((y - 10) / 3) ** 2 + ((z - 10) / 3) ** 2 < 1
    return m.astype(np.uint8)


GEOMETRIES = {
    "identity": np.eye(3),
    "flip_z": np.diag([1.0, 1.0, -1.0]),
    "flip_xy": np.diag([-1.0, -1.0, 1.0]),
    "oblique_25deg": _rot_z(25),
}


def _volume(data, direction, spacing=(0.74, 0.74, 2.5), origin=(-180.0, -160.0, 900.0)):
    return MedicalVolume(data, spacing, origin, tuple(np.asarray(direction).ravel()))


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_closed_and_aligned(geometry):
    vol = _volume(_liver_phantom(), GEOMETRIES[geometry])
    poly = build_surface_from_volume(vol, SurfaceOptions(keep_largest=True))
    report = validate_surface(poly, prepare_mask_volume(vol, keep_largest=True))
    assert report.passed, report.summary()
    assert report.n_components == 1 and report.genus == 0
    assert abs(report.volume_rel_diff) < 0.01


def test_mask_touching_image_border_is_still_closed():
    data = np.zeros((20, 30, 30), np.uint8)
    data[:, 5:25, 5:25] = 1          # fills the full Z range
    report = validate_surface(build_surface_from_volume(_volume(data, np.eye(3))),
                              _volume(data, np.eye(3)))
    assert report.is_closed and report.is_aligned, report.summary()


def test_noisy_mask_stays_closed_and_manifold():
    rng = np.random.default_rng(0)
    data = (_liver_phantom() & (rng.random((70, 110, 120)) > 0.15)).astype(np.uint8)
    vol = _volume(data, _rot_z(10))
    poly = build_surface_from_volume(vol, SurfaceOptions(keep_largest=False))
    report = validate_surface(poly, vol)
    assert report.is_closed and report.is_aligned, report.summary()
    assert report.on_boundary_fraction > 0.995


def test_multiple_components_kept_for_tumors():
    vol = _volume(_liver_phantom(), np.eye(3))
    report = validate_surface(build_surface_from_volume(vol), vol)
    assert report.n_components == 2 and report.is_closed


def test_decimation_preserves_closedness():
    vol = _volume(_liver_phantom(), np.eye(3))
    full = build_surface_from_volume(vol, SurfaceOptions(keep_largest=True))
    dec = build_surface_from_volume(vol, SurfaceOptions(keep_largest=True, decimation=0.5))
    assert dec.GetNumberOfCells() < 0.6 * full.GetNumberOfCells()
    assert validate_surface(dec, vol).is_closed


def test_empty_mask():
    vol = _volume(np.zeros((10, 10, 10), np.uint8), np.eye(3))
    poly = build_surface_from_volume(vol)
    assert poly.GetNumberOfPoints() == 0
    assert not validate_surface(poly, vol).passed


# ------------------------------------------------ the checks must catch errors
def test_detects_hole():
    vol = _volume(_liver_phantom(), np.eye(3))
    poly = build_surface_from_volume(vol, SurfaceOptions(keep_largest=True))
    ids = vtk.vtkIdTypeArray()
    ids.SetNumberOfTuples(poly.GetNumberOfCells() - 10)
    for n in range(poly.GetNumberOfCells() - 10):
        ids.SetValue(n, n)
    sel_node = vtk.vtkSelectionNode()
    sel_node.SetFieldType(vtk.vtkSelectionNode.CELL)
    sel_node.SetContentType(vtk.vtkSelectionNode.INDICES)
    sel_node.SetSelectionList(ids)
    sel = vtk.vtkSelection()
    sel.AddNode(sel_node)
    extract = vtk.vtkExtractSelection()
    extract.SetInputData(0, poly)
    extract.SetInputData(1, sel)
    surf = vtk.vtkDataSetSurfaceFilter()
    surf.SetInputConnection(extract.GetOutputPort())
    surf.Update()
    report = validate_surface(surf.GetOutput(), vol)
    assert not report.is_closed and report.boundary_edges > 0


def test_detects_shifted_mesh():
    vol = _volume(_liver_phantom(), np.eye(3))
    poly = build_surface_from_volume(vol, SurfaceOptions(keep_largest=True))
    t = vtk.vtkTransform()
    t.Translate(0.0, 0.0, 5.0)            # 2 slices
    f = vtk.vtkTransformPolyDataFilter()
    f.SetInputData(poly)
    f.SetTransform(t)
    f.Update()
    report = validate_surface(f.GetOutput(), vol)
    assert report.is_closed and not report.is_aligned


def test_detects_mask_header_mismatch():
    data = _liver_phantom()
    ct = _volume(np.zeros_like(data, dtype=np.int16), np.eye(3))
    mask = _volume(data, np.eye(3), origin=(-180.0, -160.0, 905.0))
    report = validate_surface(build_surface_from_volume(mask), mask, ct)
    assert not report.checks["header_matches_ct"]
    assert not report.is_aligned


def test_old_mesher_ignoring_direction_is_detected():
    """Regression: the previous viewer mesher dropped the direction matrix."""
    vol = _volume(_liver_phantom(), np.diag([1.0, 1.0, -1.0]))
    wrong = build_surface(vol.voxel_data, vol.spacing, vol.origin, direction=None,
                          options=SurfaceOptions(keep_largest=True))
    assert not validate_surface(wrong, vol).is_aligned


# ------------------------------------------------ end to end through NIfTI files
def test_cli_with_ras_nifti(tmp_path):
    """CT + mask stored RAS on disk -> reoriented to LPS on load -> PASS."""
    data = _liver_phantom()
    ras = np.diag([-1.0, -1.0, 1.0]).ravel()
    for name, arr in (("ct.nii.gz", data.astype(np.int16) * 60),
                      ("liver.nii.gz", data)):
        img = sitk.GetImageFromArray(arr)
        img.SetSpacing((0.74, 0.74, 2.5))
        img.SetOrigin((150.0, 140.0, -300.0))
        img.SetDirection(tuple(ras))
        sitk.WriteImage(img, str(tmp_path / name))

    code = cli_main(["--ct", str(tmp_path / "ct.nii.gz"),
                     "--mask", str(tmp_path / "liver.nii.gz"),
                     "--out", str(tmp_path / "meshes")])
    assert code == 0
    for f in ("liver.vtp", "liver.stl", "liver_mesh_report.json"):
        assert (tmp_path / "meshes" / f).exists()

    # The written STL must still be closed and on the CT.
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(tmp_path / "meshes" / "liver.stl"))
    reader.Update()
    ct = load_nifti(str(tmp_path / "ct.nii.gz"))
    mask = load_nifti(str(tmp_path / "liver.nii.gz"))
    report = validate_surface(reader.GetOutput(),
                              prepare_mask_volume(mask, keep_largest=True), ct)
    assert report.passed, report.summary()
