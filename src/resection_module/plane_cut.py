"""Plane-based virtual resection of a closed surface (pure VTK, no Qt).

Convention used everywhere in this module
-----------------------------------------
A cut is a plane (origin, normal) in patient LPS millimetres.
The normal points TOWARD THE PART THAT IS REMOVED (resected):

    removed  = side  (p - origin) . normal > 0
    retained = side  (p - origin) . normal < 0      (future liver remnant)

Each side is produced by its own vtkClipClosedSurface with cap faces
generated, so BOTH pieces are closed surfaces and their volumes can be
measured. Cap triangles carry cell label 1 ("Labels" array), original
surface triangles label 0, so the cut face can be drawn differently.

Volumes are measured twice:
  * mesh   - enclosed volume of each capped piece (divergence theorem)
  * voxel  - liver voxels whose centres fall on each side of the plane;
             with a tumour mask, tumour voxels are excluded (functional
             volume). The voxel value is the one used for the safety check.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import vtk

from src.mesh_module.surface import index_to_world_matrix
from src.mesh_module.validation import _count_feature_edges, _points, _signed_volume_and_centroid, _triangles

CAP_LABEL_ARRAY = "Labels"


# ------------------------------------------------------------------ plane
@dataclass(frozen=True)
class CutPlane:
    origin: tuple
    normal: tuple          # unit vector, points toward the REMOVED side

    @staticmethod
    def make(origin, normal) -> "CutPlane":
        n = np.asarray(normal, float)
        length = np.linalg.norm(n)
        if length < 1e-12:
            raise ValueError("Plane normal must be non-zero.")
        return CutPlane(tuple(map(float, origin)), tuple(map(float, n / length)))

    def flipped(self) -> "CutPlane":
        return CutPlane(self.origin, tuple(-np.asarray(self.normal)))

    def to_vtk(self) -> vtk.vtkPlane:
        plane = vtk.vtkPlane()
        plane.SetOrigin(*self.origin)
        plane.SetNormal(*self.normal)
        return plane

    def signed_distance(self, points) -> np.ndarray:
        return (np.asarray(points, float) - self.origin) @ np.asarray(self.normal)


# Orientation presets: base normal (toward the removed side) and two in-plane
# tilt axes, all in LPS (+X left, +Y posterior, +Z superior).
PRESETS = {
    "sagittal": dict(label="Sagittal - remove patient right",
                     normal=(-1, 0, 0), u=(0, 1, 0), v=(0, 0, 1)),
    "coronal": dict(label="Coronal - remove anterior",
                    normal=(0, -1, 0), u=(1, 0, 0), v=(0, 0, 1)),
    "axial": dict(label="Axial - remove superior",
                  normal=(0, 0, 1), u=(1, 0, 0), v=(0, 1, 0)),
}


def plane_from_controls(preset, center, offset_mm=0.0, tilt_u_deg=0.0,
                        tilt_v_deg=0.0, flip=False) -> CutPlane:
    """Plane from UI controls.

    normal = normalise(n0 + tan(a) u + tan(b) v), so tilt a rotates the plane
    about the v axis toward u (and b about u toward v). The plane passes
    through  center + offset_mm * normal. `flip` swaps removed/retained.
    """
    p = PRESETS[preset]
    n0, u, v = (np.asarray(p[k], float) for k in ("normal", "u", "v"))
    n = n0 + np.tan(np.deg2rad(tilt_u_deg)) * u + np.tan(np.deg2rad(tilt_v_deg)) * v
    n /= np.linalg.norm(n)
    origin = np.asarray(center, float) + float(offset_mm) * n
    plane = CutPlane.make(origin, n)
    return plane.flipped() if flip else plane


def controls_from_plane(preset, center, plane: CutPlane, flip=False):
    """Inverse of plane_from_controls -> (offset_mm, tilt_u_deg, tilt_v_deg).

    Used to sync the sliders after the plane was dragged in the 3D view.
    """
    p = PRESETS[preset]
    n0, u, v = (np.asarray(p[k], float) for k in ("normal", "u", "v"))
    n = np.asarray(plane.normal, float) * (-1 if flip else 1)
    if n @ n0 < 0:          # widget turned past 90 deg: same plane, other way round
        n = -n
    along = max(n @ n0, 1e-6)
    tilt_u = np.rad2deg(np.arctan((n @ u) / along))
    tilt_v = np.rad2deg(np.arctan((n @ v) / along))
    offset = (np.asarray(plane.origin, float) - center) @ n
    return float(offset), float(tilt_u), float(tilt_v)


# ------------------------------------------------------------------ mesh cut
def clip_closed_surface(poly: vtk.vtkPolyData, plane: CutPlane) -> vtk.vtkPolyData:
    """Part of a CLOSED surface on the side the plane normal points to, capped."""
    planes = vtk.vtkPlaneCollection()
    planes.AddItem(plane.to_vtk())
    clipper = vtk.vtkClipClosedSurface()
    clipper.SetInputData(poly)
    clipper.SetClippingPlanes(planes)
    clipper.GenerateFacesOn()
    clipper.GenerateOutlineOff()
    clipper.SetScalarModeToLabels()        # 0 = original surface, 1 = cap
    clipper.TriangulationErrorDisplayOff()
    clipper.Update()

    # Caps can be polygons; triangulate so every downstream tool sees triangles.
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(clipper.GetOutputPort())
    tri.PassVertsOff()
    tri.PassLinesOff()
    tri.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(tri.GetOutput())
    return out


def _mesh_stats(poly):
    if poly.GetNumberOfPoints() == 0 or poly.GetNumberOfCells() == 0:
        return 0.0, True
    volume, _ = _signed_volume_and_centroid(_points(poly), _triangles(poly))
    closed = (_count_feature_edges(poly, True, False) == 0
              and _count_feature_edges(poly, False, True) == 0)
    return abs(volume) / 1000.0, closed


# ------------------------------------------------------------------ voxel volumes
class VoxelVolumeCalculator:
    """Fast voxel-based split of a liver mask by a plane.

    The patient coordinates of all liver voxel centres are computed once; each
    cut is then one dot product. Tumour voxels (if given) are excluded, so the
    numbers are FUNCTIONAL liver volume.
    """

    def __init__(self, liver_volume, tumor_volume=None):
        mask = np.asarray(liver_volume.voxel_data) > 0
        self.tumor_excluded = False
        if tumor_volume is not None and tumor_volume.voxel_data.shape == mask.shape:
            tumor = np.asarray(tumor_volume.voxel_data) > 0
            self.tumor_volume_ml = float((mask & tumor).sum())
            mask = mask & ~tumor
            self.tumor_excluded = bool(tumor.any())
        else:
            self.tumor_volume_ml = 0.0

        affine = index_to_world_matrix(liver_volume.spacing, liver_volume.origin,
                                       liver_volume.direction)
        zyx = np.argwhere(mask)
        self._points = (zyx[:, ::-1].astype(np.float64) @ affine[:3, :3].T
                        + affine[:3, 3]).astype(np.float32)
        d = np.asarray(liver_volume.direction, float).reshape(3, 3)
        self.voxel_ml = abs(np.linalg.det(d)) * float(np.prod(liver_volume.spacing)) / 1000.0
        self.tumor_volume_ml *= self.voxel_ml
        self.total_ml = len(self._points) * self.voxel_ml

    @property
    def center(self) -> np.ndarray:
        return self._points.mean(axis=0).astype(float) if len(self._points) else np.zeros(3)

    def extent_along(self, direction) -> tuple:
        """(min, max) signed distance of liver voxels from `center` along a direction."""
        if not len(self._points):
            return 0.0, 0.0
        d = np.asarray(direction, float)
        s = (self._points - self.center) @ (d / np.linalg.norm(d))
        return float(s.min()), float(s.max())

    def split(self, plane: CutPlane) -> tuple:
        """(retained_ml, removed_ml)."""
        removed = int((plane.signed_distance(self._points) > 0).sum())
        return (len(self._points) - removed) * self.voxel_ml, removed * self.voxel_ml


# ------------------------------------------------------------------ result
@dataclass
class ResectionResult:
    plane: CutPlane | None           # None for freehand cuts
    retained: vtk.vtkPolyData
    removed: vtk.vtkPolyData
    retained_mesh_ml: float
    removed_mesh_ml: float
    retained_closed: bool
    removed_closed: bool
    total_ml: float                  # functional liver volume (voxels)
    retained_ml: float               # future liver remnant (voxels)
    removed_ml: float
    tumor_excluded: bool = False
    tumor_ml: float = 0.0
    extra: dict = field(default_factory=dict)
    # set once the cut is validated and rasterised onto the original mask
    removed_mask: object = None        # MedicalVolume, CT grid
    remnant_mask: object = None
    validation: object = None          # split.Report

    @property
    def validated(self) -> bool:
        return self.removed_mask is not None and self.validation is not None

    @property
    def remnant_fraction(self) -> float:
        return self.retained_ml / self.total_ml if self.total_ml > 0 else 0.0

    @property
    def mesh_voxel_rel_diff(self) -> float:
        """Disagreement between mesh and voxel remnant volume (consistency check)."""
        mesh_total = self.retained_mesh_ml + self.removed_mesh_ml
        if mesh_total <= 0 or self.total_ml <= 0:
            return 0.0
        return self.retained_mesh_ml / mesh_total - self.remnant_fraction

    def to_dict(self) -> dict:
        plane = {} if self.plane is None else dict(
            method="plane",
            plane_origin_lps_mm=list(self.plane.origin),
            plane_normal_lps_toward_removed=list(self.plane.normal))
        return dict(
            **plane,
            functional_liver_volume_ml=round(self.total_ml, 2),
            remnant_volume_ml=round(self.retained_ml, 2),
            resected_volume_ml=round(self.removed_ml, 2),
            remnant_percent=round(100 * self.remnant_fraction, 2),
            tumor_volume_excluded_ml=round(self.tumor_ml, 2) if self.tumor_excluded else 0.0,
            remnant_mesh_volume_ml=round(self.retained_mesh_ml, 2),
            resected_mesh_volume_ml=round(self.removed_mesh_ml, 2),
            remnant_mesh_closed=self.retained_closed,
            resected_mesh_closed=self.removed_closed,
            volumes_from=("validated voxel masks (original segmentation)" if self.validated
                          else "preview (voxel centres)"),
            validation=None if self.validation is None else self.validation.to_dict(),
            **self.extra,
        )


def resect(surface: vtk.vtkPolyData, plane: CutPlane,
           voxels: VoxelVolumeCalculator | None = None) -> ResectionResult:
    """Cut a closed liver surface into retained and removed closed pieces."""
    removed = clip_closed_surface(surface, plane)
    retained = clip_closed_surface(surface, plane.flipped())
    retained_mesh_ml, retained_closed = _mesh_stats(retained)
    removed_mesh_ml, removed_closed = _mesh_stats(removed)

    if voxels is not None:
        total = voxels.total_ml
        kept, gone = voxels.split(plane)
        tumor_excluded, tumor_ml = voxels.tumor_excluded, voxels.tumor_volume_ml
    else:                                   # mesh-only fallback
        total = retained_mesh_ml + removed_mesh_ml
        kept, gone = retained_mesh_ml, removed_mesh_ml
        tumor_excluded, tumor_ml = False, 0.0

    return ResectionResult(plane, retained, removed, retained_mesh_ml, removed_mesh_ml,
                           retained_closed, removed_closed, total, kept, gone,
                           tumor_excluded, tumor_ml)


def result_from_split(plane, liver_surface, liver_mask, ct_volume, tool, removed_mesh=None,
                      remnant_mesh=None, region_test=None, tumor_volume=None, extra=None,
                      region_mask=None):
    """Run split.split_and_validate and package everything as a ResectionResult."""
    from src.resection_module.split import mesh_is_closed, split_and_validate
    removed, remnant, meshes, report, vol = split_and_validate(
        liver_surface, liver_mask, ct_volume, tool, removed_mesh, remnant_mesh,
        region_test, tumor_volume, region_mask=region_mask)
    return ResectionResult(
        plane=plane, retained=meshes["remnant"], removed=meshes["removed"],
        retained_mesh_ml=vol["remnant_mesh_ml"], removed_mesh_ml=vol["removed_mesh_ml"],
        retained_closed=mesh_is_closed(meshes["remnant"]) if meshes["remnant"].GetNumberOfCells() else True,
        removed_closed=mesh_is_closed(meshes["removed"]) if meshes["removed"].GetNumberOfCells() else True,
        total_ml=vol["total_ml"], retained_ml=vol["retained_ml"], removed_ml=vol["removed_ml"],
        tumor_excluded=vol["tumor_excluded"], tumor_ml=vol["tumor_ml"], extra=dict(extra or {}),
        removed_mask=removed, remnant_mask=remnant, validation=report)


def finalize_plane_cut(liver_surface, liver_mask, ct_volume, plane, preview=None,
                       tumor_volume=None):
    """Validated plane cut: clipped meshes + masks rasterised on the ORIGINAL liver mask."""
    from src.resection_module.split import plane_tool
    if preview is None:
        preview = resect(liver_surface, plane)
    tool = plane_tool(plane, liver_surface.GetBounds())
    return result_from_split(
        plane, liver_surface, liver_mask, ct_volume, tool,
        removed_mesh=preview.removed, remnant_mesh=preview.retained,
        region_test=lambda p: plane.signed_distance(p) > 0, tumor_volume=tumor_volume)


def finalize_brush(session, liver_surface, liver_mask, tumor_volume=None):
    """Validated brush resection.

    The voxel state of the BrushSession is split against the ORIGINAL liver
    mask by split_and_validate; the geometric replay of every stroke
    (session.removed_at) must reproduce it exactly, and the original
    segmentation must be bit-identical to when the session started.
    """
    result = result_from_split(
        None, liver_surface, liver_mask, session.ct, None,
        region_test=session.removed_at, tumor_volume=tumor_volume,
        region_mask=session.removed,
        extra=dict(method="brush", strokes=len(session.history),
                   brush_strokes=session.strokes()))
    rep = result.validation
    rep.check("original_segmentation_unchanged", session.original_unchanged(liver_mask),
              "The original liver segmentation was modified.")
    rep.check("state_matches_stroke_replay", rep.checks.get("rasterization_matches_cut", False),
              "Undo/redo bookkeeping does not match a replay of the strokes.")
    return result
