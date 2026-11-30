"""3D brush resection: paint cuts (and restores) onto the liver.

Model (pure NumPy, no Qt, no VTK)
--------------------------------
* A stroke is a list of samples: picked surface point p_i and the viewing
  ray direction d_i at that pixel, plus the brush radius r and depth D.
* Each sample cuts a CAPSULE = the union of spheres of radius r centred on
  the segment  p_i -> p_i + D * d_i  (D = 0 -> one sphere centred on the
  surface). Consecutive samples are closer than r/2, so a stroke is a
  continuous swept region made of overlapping spheres.
* The state is ONE boolean "removed" mask on the CT grid; voxel centres are
  tested exactly (distance to segment <= r) and only voxels of the ORIGINAL
  liver mask can be removed. The original mask is never modified.
* Every operation (cut or restore) stores its geometry AND the voxels it
  actually changed, so undo / redo / reset are exact. `removed_at()` replays
  all operations geometrically from scratch, which independently verifies
  the incremental bookkeeping.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from src.core.medical_volume import MedicalVolume
from src.mesh_module.surface import index_to_world_matrix, mask_bbox
from src.mesh_module.validation import compare_headers

CUT = "cut"
RESTORE = "restore"


@dataclass
class Stroke:
    mode: str                      # CUT | RESTORE
    points: np.ndarray             # (N, 3) LPS mm, surface picks (interpolated)
    directions: np.ndarray         # (N, 3) unit viewing rays (camera -> scene)
    radius_mm: float
    depth_mm: float

    def __post_init__(self):
        self.points = np.asarray(self.points, float).reshape(-1, 3)
        d = np.asarray(self.directions, float).reshape(-1, 3)
        self.directions = d / np.linalg.norm(d, axis=1, keepdims=True)

    @property
    def segment_ends(self) -> np.ndarray:
        return self.points + self.depth_mm * self.directions

    def to_dict(self) -> dict:
        return dict(mode=self.mode, radius_mm=float(self.radius_mm), depth_mm=float(self.depth_mm),
                    points=np.round(self.points, 3).tolist(),
                    directions=np.round(self.directions, 6).tolist())


@dataclass
class _Operation:
    stroke: Stroke
    changed: np.ndarray            # flat voxel indices whose state flipped


def densify_samples(points, directions, radius_mm, max_step_fraction=0.4):
    """Insert samples so consecutive centres are at most fraction*r apart."""
    pts = np.asarray(points, float).reshape(-1, 3)
    dirs = np.asarray(directions, float).reshape(-1, 3)
    if len(pts) < 2:
        return pts, dirs
    step = max(float(radius_mm) * max_step_fraction, 1e-3)
    out_p, out_d = [pts[0]], [dirs[0]]
    for a, b, da, db in zip(pts[:-1], pts[1:], dirs[:-1], dirs[1:]):
        n = int(np.ceil(np.linalg.norm(b - a) / step))
        for k in range(1, n + 1):
            t = k / n
            out_p.append(a + t * (b - a))
            v = da + t * (db - da)
            out_d.append(v / np.linalg.norm(v))
    return np.array(out_p), np.array(out_d)


def _segment_distance(x, a, b):
    """Distance from points x (M,3) to segment a-b."""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return np.linalg.norm(x - a, axis=1)
    t = np.clip((x - a) @ ab / denom, 0.0, 1.0)
    return np.linalg.norm(x - (a + t[:, None] * ab), axis=1)


def capsule_contains(points, stroke: Stroke) -> np.ndarray:
    """Exact membership of world points in the union of a stroke's capsules."""
    x = np.asarray(points, float).reshape(-1, 3)
    inside = np.zeros(len(x), bool)
    if not len(stroke.points):
        return inside
    r = float(stroke.radius_mm)
    ends = stroke.segment_ends
    # whole-stroke box first, so each dab only looks at nearby points
    lo = np.minimum(stroke.points.min(axis=0), ends.min(axis=0)) - r
    hi = np.maximum(stroke.points.max(axis=0), ends.max(axis=0)) + r
    cand = np.flatnonzero(np.all((x >= lo) & (x <= hi), axis=1))
    xc = x[cand]
    hit = np.zeros(len(cand), bool)
    for a, b in zip(stroke.points, ends):
        dlo, dhi = np.minimum(a, b) - r, np.maximum(a, b) + r
        near = np.flatnonzero(~hit & np.all((xc >= dlo) & (xc <= dhi), axis=1))
        if len(near):
            hit[near[_segment_distance(xc[near], a, b) <= r]] = True
    inside[cand[hit]] = True
    return inside


class BrushSession:
    """Brush state on one case. The original liver mask is read-only."""

    def __init__(self, liver_mask: MedicalVolume, ct_volume: MedicalVolume):
        problems = compare_headers(liver_mask, ct_volume, _HeaderTol())
        if problems:
            raise ValueError("The liver mask is not on the CT grid (" + "; ".join(problems) +
                             "). Refusing to resample the original segmentation.")
        self.ct = ct_volume
        self.geometry = (ct_volume.spacing, ct_volume.origin, ct_volume.direction)
        self._liver = np.asarray(liver_mask.voxel_data) > 0       # a new array: never written
        self._liver.setflags(write=False)
        self.liver_digest = mask_digest(liver_mask.voxel_data)
        self.shape = self._liver.shape
        self.removed = np.zeros(self.shape, bool)
        self.history: list[_Operation] = []
        self.redo_stack: list[_Operation] = []
        self._affine = index_to_world_matrix(*self.geometry)
        self._inverse = np.linalg.inv(self._affine)
        d = np.asarray(ct_volume.direction, float).reshape(3, 3)
        self.voxel_ml = abs(np.linalg.det(d)) * float(np.prod(ct_volume.spacing)) / 1000.0
        self._liver_box = mask_bbox(self._liver)

    # ------------------------------------------------------------ geometry
    @property
    def liver(self) -> np.ndarray:
        return self._liver

    def _index_box(self, lo, hi):
        """Inclusive (z0,z1,y0,y1,x0,x1) of voxels whose centres can lie in [lo, hi]."""
        corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0])
                            for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        ijk = (self._inverse @ corners.T).T[:, :3]
        i0 = np.floor(ijk.min(axis=0)).astype(int)
        i1 = np.ceil(ijk.max(axis=0)).astype(int)
        lz0, lz1, ly0, ly1, lx0, lx1 = self._liver_box
        x0, y0, z0 = np.maximum(i0, (lx0, ly0, lz0))
        x1, y1, z1 = np.minimum(i1, (lx1, ly1, lz1))
        if x0 > x1 or y0 > y1 or z0 > z1:
            return None
        return z0, z1, y0, y1, x0, x1

    def region_indices(self, stroke: Stroke) -> np.ndarray:
        """Flat indices of LIVER voxels whose centres are inside the stroke."""
        found = []
        r = float(stroke.radius_mm)
        for a, b in zip(stroke.points, stroke.segment_ends):
            box = self._index_box(np.minimum(a, b) - r, np.maximum(a, b) + r)
            if box is None:
                continue
            z0, z1, y0, y1, x0, x1 = box
            sub = self._liver[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1]
            zyx = np.argwhere(sub) + (z0, y0, x0)
            if not len(zyx):
                continue
            world = zyx[:, ::-1] @ self._affine[:3, :3].T + self._affine[:3, 3]
            hit = zyx[_segment_distance(world, a, b) <= r]
            if len(hit):
                found.append(np.ravel_multi_index(tuple(hit.T), self.shape))
        if not found:
            return np.zeros(0, np.int64)
        return np.unique(np.concatenate(found))

    # ------------------------------------------------------------ operations
    def apply(self, stroke: Stroke) -> int:
        """Cut or restore; returns how many voxels changed state."""
        idx = self.region_indices(stroke)
        flat = self.removed.reshape(-1)
        if stroke.mode == CUT:
            changed = idx[~flat[idx]]
            flat[changed] = True
        elif stroke.mode == RESTORE:
            changed = idx[flat[idx]]
            flat[changed] = False
        else:
            raise ValueError(f"Unknown brush mode: {stroke.mode}")
        self.history.append(_Operation(stroke, changed))
        self.redo_stack.clear()
        return int(len(changed))

    def undo(self) -> bool:
        if not self.history:
            return False
        op = self.history.pop()
        self.removed.reshape(-1)[op.changed] = op.stroke.mode != CUT
        self.redo_stack.append(op)
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        op = self.redo_stack.pop()
        self.removed.reshape(-1)[op.changed] = op.stroke.mode == CUT
        self.history.append(op)
        return True

    def reset(self) -> None:
        """Back to the untouched liver (history cleared, nothing to redo)."""
        self.removed[:] = False
        self.history.clear()
        self.redo_stack.clear()

    # ------------------------------------------------------------ verification
    def removed_at(self, world_points) -> np.ndarray:
        """Geometric replay of every operation, from scratch, at world points."""
        x = np.asarray(world_points, float).reshape(-1, 3)
        state = np.zeros(len(x), bool)
        for op in self.history:
            inside = capsule_contains(x, op.stroke)
            state = state | inside if op.stroke.mode == CUT else state & ~inside
        return state

    def original_unchanged(self, liver_mask: MedicalVolume) -> bool:
        return mask_digest(liver_mask.voxel_data) == self.liver_digest

    # ------------------------------------------------------------ outputs
    @property
    def removed_mask(self) -> MedicalVolume:
        return MedicalVolume((self.removed & self._liver).astype(np.uint8), *self.geometry)

    @property
    def remnant_mask(self) -> MedicalVolume:
        return MedicalVolume((self._liver & ~self.removed).astype(np.uint8), *self.geometry)

    def volumes(self, tumor_volume=None) -> dict:
        """Functional volumes (tumour excluded) straight from the masks."""
        functional = self._liver
        tumor_ml = 0.0
        if tumor_volume is not None and tumor_volume.voxel_data.shape == self.shape:
            tumor = np.asarray(tumor_volume.voxel_data) > 0
            tumor_ml = float((self._liver & tumor).sum()) * self.voxel_ml
            functional = self._liver & ~tumor
        removed = float((functional & self.removed).sum()) * self.voxel_ml
        total = float(functional.sum()) * self.voxel_ml
        return dict(total_ml=total, removed_ml=removed, retained_ml=total - removed,
                    tumor_ml=tumor_ml, tumor_excluded=tumor_ml > 0)

    def strokes(self) -> list:
        return [op.stroke.to_dict() for op in self.history]


@dataclass(frozen=True)
class _HeaderTol:
    header_mm: float = 1e-3
    header_direction: float = 1e-4


def mask_digest(array) -> str:
    a = np.ascontiguousarray(np.asarray(array) > 0)
    return hashlib.sha1(a.tobytes() + str(a.shape).encode()).hexdigest()
