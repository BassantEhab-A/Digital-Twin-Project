"""Tests for splitting, validation and rasterisation onto the original mask."""
import numpy as np
import pytest
import SimpleITK as sitk

from src.core.medical_volume import MedicalVolume
from src.io.nifti_io import load_nifti
from src.mesh_module import SurfaceOptions, build_surface_from_volume, prepare_mask_volume
from src.resection_module import (VoxelVolumeCalculator, finalize_plane_cut, plane_from_controls,
                                  rasterize_closed_surface, resect, save_mask_like_reference,
                                  split_and_validate, verify_saved_masks)
from src.resection_module.split import box_surface, plane_tool
from tests.test_mesh import GEOMETRIES, _liver_phantom, _volume


def _case(geometry):
    liver = _volume(_liver_phantom(), GEOMETRIES[geometry])        # ORIGINAL (has a small blob)
    ct = MedicalVolume(liver.voxel_data.astype(np.int16) * 60, liver.spacing, liver.origin,
                       liver.direction)
    surface = build_surface_from_volume(prepare_mask_volume(liver, True), SurfaceOptions())
    return liver, ct, surface


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_plane_split_validated(geometry):
    liver, ct, surface = _case(geometry)
    vox = VoxelVolumeCalculator(liver)
    plane = plane_from_controls("sagittal", vox.center, 8, 20, -10)
    result = finalize_plane_cut(surface, liver, ct, plane)
    rep = result.validation
    assert rep.passed, rep.messages
    # closure + components
    assert result.retained_closed and result.removed_closed
    assert rep.values["removed_mesh_components_significant"] == 1
    # volume conservation: masks exactly, meshes to 0.2 %
    assert rep.checks["masks_partition_original_exactly"]
    assert abs(rep.values["mesh_conservation_rel"]) < 0.002
    # rasterised tool == exact half-space test
    assert rep.values["raster_vs_exact_differing_voxels"] == 0
    # preview (voxel centres) and validated masks agree
    preview = resect(surface, plane, vox)
    assert result.removed_ml == pytest.approx(preview.removed_ml)


def test_original_segmentation_is_preserved():
    """Masks partition the ORIGINAL mask - incl. the piece the display mesh drops."""
    liver, ct, surface = _case("identity")
    plane = plane_from_controls("sagittal", VoxelVolumeCalculator(liver).center)
    result = finalize_plane_cut(surface, liver, ct, plane)
    removed = result.removed_mask.voxel_data.astype(bool)
    remnant = result.remnant_mask.voxel_data.astype(bool)
    original = liver.voxel_data > 0
    assert np.array_equal(removed | remnant, original) and not (removed & remnant).any()
    assert original[:20, :20, :20].any()                             # the small blob ...
    assert (removed | remnant)[:20, :20, :20].sum() == original[:20, :20, :20].sum()  # ... kept
    assert result.validation.values["segmentation_outside_largest_component_ml"] > 0
    # masks are on the CT grid
    for m in (result.removed_mask, result.remnant_mask):
        assert m.voxel_data.shape == ct.voxel_data.shape
        assert m.spacing == ct.spacing and m.origin == ct.origin and m.direction == ct.direction


def test_refuses_to_resample():
    liver, ct, surface = _case("identity")
    shifted = MedicalVolume(liver.voxel_data, liver.spacing,
                            (liver.origin[0] + 2.0, *liver.origin[1:]), liver.direction)
    plane = plane_from_controls("sagittal", VoxelVolumeCalculator(liver).center)
    with pytest.raises(ValueError, match="Refusing to resample"):
        finalize_plane_cut(surface, shifted, ct, plane)


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_rasterize_box_exact(geometry):
    _, ct, _ = _case(geometry)
    affine_pts = np.argwhere(np.ones((6, 6, 6), bool))
    # a box in world space; compare with direct centre-in-box test
    from src.mesh_module.surface import index_to_world_matrix
    m = index_to_world_matrix(ct.spacing, ct.origin, ct.direction)
    zyx = np.argwhere(np.ones(ct.voxel_data.shape, bool))[::7]
    world = zyx[:, ::-1] @ m[:3, :3].T + m[:3, 3]
    c = world.mean(axis=0)
    bounds = (c[0] - 20.3, c[0] + 17.1, c[1] - 11.7, c[1] + 25.2, c[2] - 15.4, c[2] + 9.9)
    raster = rasterize_closed_surface(box_surface(bounds), ct)[tuple(zyx.T)]
    exact = ((world[:, 0] > bounds[0]) & (world[:, 0] < bounds[1]) & (world[:, 1] > bounds[2])
             & (world[:, 1] < bounds[3]) & (world[:, 2] > bounds[4]) & (world[:, 2] < bounds[5]))
    assert np.array_equal(raster, exact)
    assert len(affine_pts)


def test_detached_remnant_and_components():
    """Removing the bridge of a dumbbell leaves two remnant pieces -> warning."""
    data = np.zeros((40, 40, 90), np.uint8)
    z, y, x = np.mgrid[:40, :40, :90]
    data[((x - 20) ** 2 + (y - 20) ** 2 + (z - 20) ** 2) < 15 ** 2] = 1
    data[((x - 70) ** 2 + (y - 20) ** 2 + (z - 20) ** 2) < 15 ** 2] = 1
    data[16:24, 16:24, 20:70] = 1                                     # bridge
    liver = MedicalVolume(data, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), tuple(np.eye(3).ravel()))
    surface = build_surface_from_volume(liver)
    tool = box_surface((40.0, 50.0, -5.0, 45.0, -5.0, 45.0))          # cuts the bridge only
    removed, remnant, meshes, rep, vols = split_and_validate(surface, liver, liver, tool)
    assert rep.passed, rep.messages
    assert rep.values["remnant_voxel_components_significant"] == 2
    assert rep.values["remnant_mesh_components_significant"] == 2
    assert rep.values["detached_remnant_ml"] > 1.0 and rep.warnings
    assert rep.values["removed_voxels"] == 8 * 8 * 10


def test_save_in_original_orientation_and_verify(tmp_path):
    """Liver file stored RAS on disk; masks are written back RAS, voxel-exact."""
    data = _liver_phantom()
    ras = np.diag([-1.0, -1.0, 1.0]).ravel()
    for name, arr in (("ct.nii.gz", data.astype(np.int16) * 60), ("liver.nii.gz", data)):
        img = sitk.GetImageFromArray(arr)
        img.SetSpacing((0.74, 0.74, 2.5))
        img.SetOrigin((150.0, 140.0, -300.0))
        img.SetDirection(tuple(ras))
        sitk.WriteImage(img, str(tmp_path / name))
    ct = load_nifti(str(tmp_path / "ct.nii.gz"))                       # reoriented to LPS
    liver = load_nifti(str(tmp_path / "liver.nii.gz"))
    surface = build_surface_from_volume(prepare_mask_volume(liver, True))
    plane = plane_from_controls("coronal", VoxelVolumeCalculator(liver).center, 4, 15, 0)
    result = finalize_plane_cut(surface, liver, ct, plane)
    assert result.validation.passed
    for name, vol in (("removed", result.removed_mask), ("remnant", result.remnant_mask)):
        save_mask_like_reference(vol, tmp_path / f"{name}.nii.gz", tmp_path / "liver.nii.gz")
    check = verify_saved_masks(tmp_path / "removed.nii.gz", tmp_path / "remnant.nii.gz",
                               tmp_path / "liver.nii.gz")
    assert check.passed, check.messages
    written = sitk.ReadImage(str(tmp_path / "removed.nii.gz"))
    assert np.allclose(written.GetDirection(), ras)                   # original orientation


def test_plane_tool_is_closed():
    liver, _, surface = _case("oblique_25deg")
    plane = plane_from_controls("axial", VoxelVolumeCalculator(liver).center, 0, 30, 30)
    from src.resection_module.split import mesh_is_closed
    assert mesh_is_closed(plane_tool(plane, surface.GetBounds()))
