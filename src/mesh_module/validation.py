"""Quality checks for a mask surface: is it closed, and does it sit on the CT?

Closed (watertight) surface
    * no boundary edges        (an edge used by only one triangle = a hole)
    * no non-manifold edges    (an edge shared by 3+ triangles)
    * consistent outward orientation (signed volume > 0)

Aligned with the CT
    * the mask header (shape, spacing, origin, direction) equals the CT's
    * every mesh vertex, mapped back into the CT voxel grid, lies within
      `boundary_tolerance_vox` voxels of the mask's inside/outside boundary
    * mesh bounding box matches the mask's voxel-edge bounding box
    * mesh volume centroid matches the mask's voxel centroid
    * mesh enclosed volume matches voxel count x voxel volume

All distances are mm in patient (LPS) space.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import vtk
from vtk.util import numpy_support

from src.mesh_module.surface import index_to_world_matrix, mask_bbox


@dataclass(frozen=True)
class Tolerances:
    header_mm: float = 1e-3              # origin / spacing agreement
    header_direction: float = 1e-4       # direction-cosine agreement
    boundary_tolerance_vox: int = 1      # vertex -> mask boundary, in voxels
    min_on_boundary_fraction: float = 0.995
    bounds_vox: float = 1.0              # bbox difference, in voxels per axis
    centroid_mm: float = 1.0
    volume_rel: float = 0.05             # |mesh - voxel| / voxel


@dataclass
class MeshReport:
    n_points: int = 0
    n_triangles: int = 0
    n_components: int = 0
    boundary_edges: int = 0
    non_manifold_edges: int = 0
    euler_characteristic: int = 0
    genus: float = 0.0
    signed_volume_ml: float = 0.0
    voxel_volume_ml: float = 0.0
    volume_rel_diff: float = 0.0
    centroid_offset_mm: float = 0.0
    max_bounds_offset_mm: float = 0.0
    on_boundary_fraction: float = 0.0
    outside_ct_points: int = 0
    header_mismatches: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)       # name -> bool

    @property
    def is_closed(self) -> bool:
        return bool(self.checks.get("closed", False))

    @property
    def is_aligned(self) -> bool:
        keys = ("header_matches_ct", "vertices_on_mask_boundary",
                "bounds_match", "centroid_matches", "inside_ct")
        return all(self.checks.get(k, False) for k in keys)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(is_closed=self.is_closed, is_aligned=self.is_aligned,
                    passed=self.passed)
        return data

    def to_json(self, path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, default=float)

    def summary(self) -> str:
        lines = [
            f"Mesh: {self.n_points:,} points, {self.n_triangles:,} triangles, "
            f"{self.n_components} component(s), genus {self.genus:g}",
            f"Closed:  {'YES' if self.is_closed else 'NO'}  "
            f"(boundary edges {self.boundary_edges}, non-manifold edges "
            f"{self.non_manifold_edges}, signed volume {self.signed_volume_ml:.1f} mL)",
            f"Aligned: {'YES' if self.is_aligned else 'NO'}  "
            f"({100 * self.on_boundary_fraction:.2f}% of vertices on the mask boundary, "
            f"centroid offset {self.centroid_offset_mm:.2f} mm, "
            f"max bounds offset {self.max_bounds_offset_mm:.2f} mm)",
            f"Volume:  mesh {self.signed_volume_ml:.1f} mL vs voxels "
            f"{self.voxel_volume_ml:.1f} mL ({100 * self.volume_rel_diff:+.2f}%)",
        ]
        if self.header_mismatches:
            lines.append("Header mismatch vs CT: " + "; ".join(self.header_mismatches))
        failed = [k for k, ok in self.checks.items() if not ok]
        lines.append("RESULT:  " + ("PASS" if self.passed else "FAIL: " + ", ".join(failed)))
        return "\n".join(lines)


# ------------------------------------------------------------- helpers
def _points(poly) -> np.ndarray:
    return numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(float)


def _triangles(poly) -> np.ndarray:
    cells = numpy_support.vtk_to_numpy(poly.GetPolys().GetConnectivityArray())
    return cells.reshape(-1, 3).astype(np.int64)


def _count_feature_edges(poly, boundary: bool, non_manifold: bool) -> int:
    fe = vtk.vtkFeatureEdges()
    fe.SetInputData(poly)
    fe.FeatureEdgesOff()
    fe.ManifoldEdgesOff()
    fe.BoundaryEdgesOn() if boundary else fe.BoundaryEdgesOff()
    fe.NonManifoldEdgesOn() if non_manifold else fe.NonManifoldEdgesOff()
    fe.Update()
    return int(fe.GetOutput().GetNumberOfCells())


def _n_components(poly) -> int:
    conn = vtk.vtkPolyDataConnectivityFilter()
    conn.SetInputData(poly)
    conn.SetExtractionModeToAllRegions()
    conn.Update()
    return int(conn.GetNumberOfExtractedRegions())


def _signed_volume_and_centroid(pts, tris):
    """Divergence theorem over a closed, outward-oriented triangle mesh."""
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0     # signed tetra volumes
    vol = float(v.sum())
    if abs(vol) < 1e-12:
        return vol, np.full(3, np.nan)
    centroid = ((a + b + c) / 4.0 * v[:, None]).sum(axis=0) / vol
    return vol, centroid


def compare_headers(mask_volume, ct_volume, tol: Tolerances) -> list:
    """List of human-readable differences between mask and CT geometry."""
    problems = []
    if mask_volume.voxel_data.shape != ct_volume.voxel_data.shape:
        problems.append(f"shape {mask_volume.voxel_data.shape} != {ct_volume.voxel_data.shape}")
    for name, t in (("spacing", tol.header_mm), ("origin", tol.header_mm),
                    ("direction", tol.header_direction)):
        m = np.asarray(getattr(mask_volume, name), float)
        c = np.asarray(getattr(ct_volume, name), float)
        if m.shape != c.shape or np.max(np.abs(m - c)) > t:
            problems.append(f"{name} {tuple(np.round(m, 4))} != {tuple(np.round(c, 4))}")
    return problems


# ------------------------------------------------------------- validate
def validate_surface(poly, mask_volume, ct_volume=None,
                     tol: Tolerances | None = None) -> MeshReport:
    """Run all closedness and alignment checks.

    mask_volume : MedicalVolume the surface was generated from.
    ct_volume   : MedicalVolume of the CT (default: the mask's own grid).
                  Alignment is measured on the CT grid, so a mask whose header
                  disagrees with the CT fails here.
    """
    tol = tol or Tolerances()
    ct_volume = ct_volume if ct_volume is not None else mask_volume
    report = MeshReport()

    if poly is None or poly.GetNumberOfPoints() == 0:
        report.checks["non_empty"] = False
        return report
    report.checks["non_empty"] = True

    pts, tris = _points(poly), _triangles(poly)
    report.n_points, report.n_triangles = len(pts), len(tris)

    # ---------------------------------------------------- topology
    report.boundary_edges = _count_feature_edges(poly, boundary=True, non_manifold=False)
    report.non_manifold_edges = _count_feature_edges(poly, boundary=False, non_manifold=True)
    report.n_components = _n_components(poly)

    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    n_edges = len(np.unique(edges, axis=0))
    used_points = len(np.unique(tris))
    report.euler_characteristic = int(used_points - n_edges + len(tris))
    report.genus = (2 * report.n_components - report.euler_characteristic) / 2.0

    vol_mm3, centroid = _signed_volume_and_centroid(pts, tris)
    report.signed_volume_ml = vol_mm3 / 1000.0

    report.checks["closed"] = (report.boundary_edges == 0
                               and report.non_manifold_edges == 0)
    report.checks["outward_normals"] = vol_mm3 > 0

    # ---------------------------------------------------- volume
    mask = np.asarray(mask_volume.voxel_data) > 0
    d_mask = np.asarray(mask_volume.direction, float).reshape(3, 3)
    voxel_mm3 = abs(np.linalg.det(d_mask)) * float(np.prod(mask_volume.spacing))
    report.voxel_volume_ml = mask.sum() * voxel_mm3 / 1000.0
    if report.voxel_volume_ml > 0:
        report.volume_rel_diff = (report.signed_volume_ml - report.voxel_volume_ml) / report.voxel_volume_ml
    report.checks["volume_matches"] = abs(report.volume_rel_diff) <= tol.volume_rel

    # ---------------------------------------------------- header vs CT
    report.header_mismatches = compare_headers(mask_volume, ct_volume, tol)
    report.checks["header_matches_ct"] = not report.header_mismatches

    # ---------------------------------------------------- vertices on the CT grid
    ct_affine = index_to_world_matrix(ct_volume.spacing, ct_volume.origin, ct_volume.direction)
    ijk = (np.linalg.inv(ct_affine) @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
    shape_xyz = np.array(ct_volume.voxel_data.shape[::-1])
    # A mask cut by the scan's field of view is capped exactly on the image
    # edge (index -0.5); allow half a voxel for rounding and smoothing.
    outside = np.any((ijk < -1.0) | (ijk > shape_xyz - 0.0), axis=1)
    report.outside_ct_points = int(outside.sum())
    report.checks["inside_ct"] = report.outside_ct_points == 0

    # Sample the mask (resampled onto the CT grid only if the grids agree in
    # shape; otherwise every vertex counts as misaligned).
    if mask.shape == ct_volume.voxel_data.shape:
        r = int(tol.boundary_tolerance_vox)
        padded = np.pad(mask, r + 1)
        idx = np.rint(ijk).astype(np.int64) + r + 1          # (x, y, z) into padded
        idx = np.clip(idx, 0, np.array(padded.shape[::-1]) - 1)
        any_in = np.zeros(len(idx), bool)
        any_out = np.zeros(len(idx), bool)
        hi = np.array(padded.shape[::-1]) - 1
        for dz in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    q = np.clip(idx + (dx, dy, dz), 0, hi)
                    v = padded[q[:, 2], q[:, 1], q[:, 0]]
                    any_in |= v
                    any_out |= ~v
        on_boundary = any_in & any_out & ~outside
        report.on_boundary_fraction = float(on_boundary.mean())
    report.checks["vertices_on_mask_boundary"] = (
        report.on_boundary_fraction >= tol.min_on_boundary_fraction)

    # ---------------------------------------------------- bounds + centroid (CT grid)
    # Compared along the CT's own index axes (works for oblique grids):
    # an iso-0.5 surface spans [first voxel - 0.5, last voxel + 0.5].
    box = mask_bbox(mask)
    z0, z1, y0, y1, x0, x1 = box
    expected = np.array([[x0, y0, z0], [x1, y1, z1]], float) + [[-0.5], [0.5]]
    actual = np.array([ijk.min(axis=0), ijk.max(axis=0)])
    offsets_mm = np.abs(actual - expected) * np.asarray(ct_volume.spacing, float)
    report.max_bounds_offset_mm = float(offsets_mm.max())
    report.checks["bounds_match"] = bool(
        report.max_bounds_offset_mm <= tol.bounds_vox * max(ct_volume.spacing))

    zyx = np.argwhere(mask).mean(axis=0)
    voxel_centroid = (ct_affine @ np.r_[zyx[::-1], 1.0])[:3]
    report.centroid_offset_mm = float(np.linalg.norm(centroid - voxel_centroid))
    report.checks["centroid_matches"] = report.centroid_offset_mm <= tol.centroid_mm

    return report
