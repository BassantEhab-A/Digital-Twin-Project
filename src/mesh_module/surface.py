"""Binary mask -> closed triangle surface in patient (LPS) millimetres.

Pipeline (pure VTK, no Qt):

    mask (Z, Y, X)
      -> keep largest 6-connected piece (optional, voxel space)
      -> crop to bounding box + 1 empty voxel on every side   (guarantees a closed surface)
      -> vtkFlyingEdges3D at iso-value 0.5                     (index space)
      -> index -> patient transform  origin + D @ diag(spacing) @ ijk
      -> vtkWindowedSincPolyDataFilter                         (removes voxel staircase, keeps topology)
      -> vtkDecimatePro with PreserveTopology (optional)
      -> vtkPolyDataNormals, consistent + outward, no splitting

Why the explicit transform: the image *direction* matrix (D) is applied here
instead of relying on vtkImageData's own direction support, so the result is
correct for any VTK version and for oblique / flipped acquisitions.

Coordinates follow SimpleITK conventions: `origin` is the CENTRE of voxel
(0, 0, 0); `spacing` and `origin` are (x, y, z); `direction` is a flattened
row-major 3x3 matrix whose columns are the index axes in patient space.
For volumes loaded by src.io (DICOM, or NIfTI reoriented to LPS) the mesh is
therefore in LPS millimetres: +X = Left, +Y = Posterior, +Z = Superior.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
import vtk
from vtkmodules.util import numpy_support


@dataclass(frozen=True)
class SurfaceOptions:
    """Mesh-generation settings.

    smoothing_factor : 0 = no smoothing ... 1 = strong. Mapped like 3D Slicer:
                       windowed-sinc pass band = 10 ** (-4 * factor).
    smoothing_iterations : windowed-sinc iterations.
    keep_largest     : drop every piece except the biggest (liver, segments).
    decimation       : fraction of triangles to remove (0 = keep all).
    """
    smoothing_factor: float = 0.3
    smoothing_iterations: int = 20
    keep_largest: bool = False
    decimation: float = 0.0


# ---------------------------------------------------------------- geometry
def index_to_world_matrix(spacing_xyz, origin_xyz, direction) -> np.ndarray:
    """4x4 matrix mapping continuous voxel index (i, j, k, 1) -> patient mm."""
    d = np.asarray(direction, dtype=float).reshape(3, 3)
    s = np.diag(np.asarray(spacing_xyz, dtype=float))
    m = np.eye(4)
    m[:3, :3] = d @ s
    m[:3, 3] = np.asarray(origin_xyz, dtype=float)
    return m


def mask_bbox(binary: np.ndarray):
    """Inclusive voxel bounding box (z0, z1, y0, y1, x0, x1), or None if empty."""
    if not np.any(binary):
        return None
    zs = np.flatnonzero(binary.any(axis=(1, 2)))
    ys = np.flatnonzero(binary.any(axis=(0, 2)))
    xs = np.flatnonzero(binary.any(axis=(0, 1)))
    return (int(zs[0]), int(zs[-1]), int(ys[0]), int(ys[-1]), int(xs[0]), int(xs[-1]))


def mask_world_bounds(mask_zyx, spacing_xyz, origin_xyz, direction):
    """(xmin, xmax, ymin, ymax, zmin, zmax) in mm of the mask's voxel *edges*.

    This is where an iso-0.5 surface of the mask lies. Works for any
    direction matrix (the 8 corners of the index box are transformed).
    """
    box = mask_bbox(np.asarray(mask_zyx) > 0)
    if box is None:
        return None
    z0, z1, y0, y1, x0, x1 = box
    corners = np.array(
        [[i, j, k, 1.0]
         for i in (x0 - 0.5, x1 + 0.5)
         for j in (y0 - 0.5, y1 + 0.5)
         for k in (z0 - 0.5, z1 + 0.5)]
    )
    world = (index_to_world_matrix(spacing_xyz, origin_xyz, direction) @ corners.T).T[:, :3]
    lo, hi = world.min(axis=0), world.max(axis=0)
    return (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


def _vtk_matrix(m: np.ndarray) -> vtk.vtkMatrix4x4:
    out = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            out.SetElement(r, c, float(m[r, c]))
    return out


def largest_component(mask_zyx) -> np.ndarray:
    """Largest face-connected (6-connected) piece of a binary mask, as uint8.

    Done in voxel space, before meshing, so the mesh and the mask it is
    validated against describe exactly the same voxels, and internal
    cavities keep their inner surface.
    """
    binary = (np.asarray(mask_zyx) > 0).astype(np.uint8)
    if not binary.any():
        return binary
    labels = sitk.RelabelComponent(                       # 1 = largest
        sitk.ConnectedComponent(sitk.GetImageFromArray(binary), False))
    return (sitk.GetArrayViewFromImage(labels) == 1).astype(np.uint8)


def prepare_mask_volume(mask_volume, keep_largest=False):
    """The MedicalVolume that will actually be meshed (same geometry)."""
    if not keep_largest:
        return mask_volume
    from src.core.medical_volume import MedicalVolume
    return MedicalVolume(largest_component(mask_volume.voxel_data),
                         mask_volume.spacing, mask_volume.origin,
                         mask_volume.direction, mask_volume.metadata)


# ------------------------------------------------------------------ build
def build_surface(mask_zyx, spacing_xyz, origin_xyz, direction=None,
                  options: SurfaceOptions | None = None) -> vtk.vtkPolyData:
    """Generate the surface of a binary mask with vtkFlyingEdges3D.

    Returns an empty vtkPolyData when the mask is empty.
    """
    options = options or SurfaceOptions()
    if direction is None:
        direction = np.eye(3).ravel()

    binary = np.asarray(mask_zyx) > 0
    if options.keep_largest:
        binary = largest_component(binary) > 0
    box = mask_bbox(binary)
    if box is None:
        return vtk.vtkPolyData()

    z0, z1, y0, y1, x0, x1 = box
    # Crop (speed / memory) and pad by one empty voxel so the iso-surface can
    # never touch the edge of the image -> always closed.
    crop = np.pad(binary[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1], 1).astype(np.uint8)
    nz, ny, nx = crop.shape

    # A C-ordered (Z, Y, X) array is X-fastest, which is exactly VTK's layout.
    image = vtk.vtkImageData()
    image.SetDimensions(nx, ny, nz)
    image.SetSpacing(1.0, 1.0, 1.0)
    image.SetOrigin(x0 - 1.0, y0 - 1.0, z0 - 1.0)   # index of the padded corner
    scalars = numpy_support.numpy_to_vtk(crop.ravel(), deep=True,
                                         array_type=vtk.VTK_UNSIGNED_CHAR)
    scalars.SetName("mask")
    image.GetPointData().SetScalars(scalars)

    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(image)
    fe.SetValue(0, 0.5)
    fe.ComputeNormalsOff()
    fe.ComputeGradientsOff()
    fe.ComputeScalarsOff()
    fe.InterpolateAttributesOff()
    fe.Update()
    surface = fe.GetOutput()
    if surface.GetNumberOfPoints() == 0:
        return vtk.vtkPolyData()

    # index space -> patient mm
    transform = vtk.vtkTransform()
    transform.SetMatrix(_vtk_matrix(index_to_world_matrix(spacing_xyz, origin_xyz, direction)))
    to_world = vtk.vtkTransformPolyDataFilter()
    to_world.SetInputData(surface)
    to_world.SetTransform(transform)
    to_world.Update()
    surface = to_world.GetOutput()

    if options.smoothing_factor > 0 and options.smoothing_iterations > 0:
        smoother = vtk.vtkWindowedSincPolyDataFilter()
        smoother.SetInputData(surface)
        smoother.SetNumberOfIterations(int(options.smoothing_iterations))
        smoother.SetPassBand(10.0 ** (-4.0 * float(options.smoothing_factor)))
        smoother.NormalizeCoordinatesOn()
        smoother.BoundarySmoothingOff()
        smoother.FeatureEdgeSmoothingOff()
        smoother.NonManifoldSmoothingOn()
        smoother.Update()
        surface = smoother.GetOutput()

    if options.decimation > 0:
        dec = vtk.vtkDecimatePro()
        dec.SetInputData(surface)
        dec.SetTargetReduction(float(options.decimation))
        dec.PreserveTopologyOn()                 # never tear the surface open
        dec.SplittingOff()
        dec.BoundaryVertexDeletionOff()
        dec.Update()
        surface = dec.GetOutput()

    # Splitting MUST stay off: it duplicates points along sharp edges, which
    # would open the surface. AutoOrient makes normals point outward (also
    # fixes the triangle winding when det(direction) = -1).
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(surface)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.Update()

    result = vtk.vtkPolyData()
    result.DeepCopy(normals.GetOutput())
    return result


def build_surface_from_volume(mask_volume, options: SurfaceOptions | None = None):
    """Convenience wrapper for a src.core.medical_volume.MedicalVolume mask.

    Uses the mask's OWN geometry, so the mesh is placed correctly in patient
    space even if the mask was stored with a different layout than the CT.
    """
    return build_surface(mask_volume.voxel_data, mask_volume.spacing,
                         mask_volume.origin, mask_volume.direction, options)


# ------------------------------------------------------------------ export
def save_surface(polydata: vtk.vtkPolyData, path) -> None:
    """Write .vtp (full precision, normals) or .stl (binary) by extension.

    STL has no coordinate-system field; files are LPS mm (the default that
    3D Slicer assumes when it opens an STL).
    """
    path = str(path)
    lower = path.lower()
    if lower.endswith(".vtp"):
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetDataModeToBinary()
    elif lower.endswith(".stl"):
        writer = vtk.vtkSTLWriter()
        writer.SetFileTypeToBinary()
        writer.SetHeader("SPACE=LPS")
    elif lower.endswith(".ply"):
        writer = vtk.vtkPLYWriter()
        writer.SetFileTypeToBinary()
    else:
        raise ValueError(f"Unsupported mesh format: {path}")
    writer.SetFileName(path)
    writer.SetInputData(polydata)
    if not writer.Write():
        raise OSError(f"Could not write mesh: {path}")
