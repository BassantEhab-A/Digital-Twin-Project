"""Voxel grid <-> patient coordinates (LPS mm). No VTK, no Qt.

The only place that knows how spacing, origin and direction combine, and what
"on the same grid" means. Arrays are (Z, Y, X); spacing and origin are (x, y, z).
"""
from __future__ import annotations

import numpy as np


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


def geometry_differences(volume, reference, mm=1e-3, direction=1e-4) -> list:
    """Readable list of the ways the grid of a volume differs from a reference grid.

    mm        : largest difference of any spacing or origin component
    direction : largest difference of any direction cosine
    """
    differences = []
    if volume.voxel_data.shape != reference.voxel_data.shape:
        differences.append(f"shape (Z,Y,X) {volume.voxel_data.shape} != "
                           f"{reference.voxel_data.shape}")
    for name, limit in (("spacing", mm), ("origin", mm), ("direction", direction)):
        a = np.asarray(getattr(volume, name), float)
        b = np.asarray(getattr(reference, name), float)
        if a.shape != b.shape or np.max(np.abs(a - b)) > limit:
            differences.append(f"{name} {tuple(np.round(a, 4).tolist())} != "
                               f"{tuple(np.round(b, 4).tolist())}")
    return differences


class Frame:
    """Array-axis mm (z, y, x) <-> LPS mm."""

    def __init__(self, volume):
        affine = index_to_world_matrix(volume.spacing, volume.origin, volume.direction)
        self.spacing = np.asarray(volume.spacing_zyx, float)
        self.axes = affine[:3, :3] / np.asarray(volume.spacing, float)   # unit xyz axes
        self.origin = affine[:3, 3]

    def lps(self, mm):
        return np.asarray(mm)[..., ::-1] @ self.axes.T + self.origin

    def mm(self, lps):
        return ((np.asarray(lps, float) - self.origin) @ np.linalg.inv(self.axes).T)[..., ::-1]

    def sample(self, array, lps):
        """Value of the voxel containing each LPS point; 0 outside the grid."""
        index = np.rint(self.mm(lps) / self.spacing).astype(int)
        ok = ((index >= 0) & (index < array.shape)).all(axis=1)
        values = np.zeros(len(index), array.dtype)
        values[ok] = array[tuple(index[ok].T)]
        return values

    def point(self, mm) -> list:
        return [round(float(v), 3) for v in self.lps(mm)]

    def describe(self, cut) -> dict:
        numbers = {k: round(v, 2) for k, v in cut.items() if k != "point_mm"}
        return dict(point_lps=self.point(cut["point_mm"]), **numbers)
