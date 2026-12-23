"""Portal supply / hepatic drainage territories by nearest branch.

GEOMETRIC APPROXIMATION, not measured perfusion: every liver voxel is given to
the vessel whose centreline is nearest (a Voronoi partition of the liver).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from src.core.medical_volume import MedicalVolume
from src.core.geometry import Frame, mask_bbox
from src.vascular_module.graph import VascularGraph

LABEL = "GEOMETRIC APPROXIMATION (nearest branch), not measured perfusion"
_CHUNK = 400_000                                # voxels per query, to limit memory


@dataclass
class NearestBranch:
    """The vessel point nearest to every liver voxel (independent of any cut)."""
    frame: Frame
    points: np.ndarray              # (n, 3) LPS mm, along every edge, ends included
    edge: np.ndarray                # (n,) index of the edge of each point
    voxels: np.ndarray              # (m, 3) liver voxels, zyx
    nearest: np.ndarray             # (m,) index into points
    distance: np.ndarray            # (m,) mm

    @property
    def voxel_ml(self) -> float:
        return float(np.prod(self.frame.spacing)) * abs(np.linalg.det(self.frame.axes)) / 1000.0


def sample_edges(graph: VascularGraph, step_mm: float):
    """Points at most `step_mm` apart along every edge, both ends included."""
    points, owner = [], []
    for number, edge in enumerate(graph.edges):
        line = np.asarray(edge.centerline_lps, float)
        pieces = [line[:1]]
        for a, b in zip(line[:-1], line[1:]):
            n = max(int(np.ceil(np.linalg.norm(b - a) / step_mm)), 1)
            pieces.append(a + np.arange(1, n + 1)[:, None] / n * (b - a))
        points.append(np.concatenate(pieces))
        owner.append(np.full(len(points[-1]), number, np.int32))
    if not points:
        return np.empty((0, 3)), np.empty(0, np.int32)
    return np.concatenate(points), np.concatenate(owner)


def nearest_branch(graph: VascularGraph, liver: MedicalVolume) -> NearestBranch:
    """Nearest vessel point of every liver voxel.

    Only the parts of the vessels inside the liver take part: the trunk outside
    it gives no branch to the tissue. A point shared by several edges (a
    bifurcation) belongs to the edge that arrives there.
    """
    mask = np.asarray(liver.voxel_data) > 0
    if not mask.any():
        raise ValueError("The liver mask is empty.")
    frame = Frame(liver)
    points, edge = sample_edges(graph, 0.5 * float(min(liver.spacing)))
    usable = frame.sample(mask, points) if len(points) else np.empty(0, bool)
    if len(points):
        first = np.flatnonzero(np.r_[True, np.diff(edge) > 0])
        child = np.array([e.parent is not None for e in graph.edges])
        usable[first[child]] = False
    if not usable.any():
        raise ValueError(f"No {graph.kind} vessel runs inside the liver mask.")
    index = np.flatnonzero(usable)
    finder = cKDTree(frame.mm(points[index]))

    z0, z1, y0, y1, x0, x1 = mask_bbox(mask)
    box = np.s_[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1]
    voxels = np.argwhere(mask[box]).astype(np.int32) + np.array([z0, y0, x0], np.int32)
    nearest = np.empty(len(voxels), np.int32)
    distance = np.empty(len(voxels), np.float32)
    for i in range(0, len(voxels), _CHUNK):
        part = slice(i, i + _CHUNK)
        distance[part], found = finder.query(voxels[part] * frame.spacing, workers=-1)
        nearest[part] = index[found]
    return NearestBranch(frame, points, edge, voxels, nearest, distance)


@dataclass
class Territories:
    kind: str                       # "portal supply" or "hepatic drainage"
    labels: MedicalVolume           # 0 = outside the liver, n = rows[n - 1]
    rows: list                      # one per edge, in graph order
    label: str = LABEL
    warnings: list = field(default_factory=list)


def estimate_territories(graph: VascularGraph, liver: MedicalVolume) -> Territories:
    """Nearest-branch territory of every edge (see nearest_branch).

    territory_ml: tissue nearest to the edge itself
    subtree_ml  : the same for the edge and everything beyond it, i.e. the
                  tissue that depends on the edge
    """
    found = nearest_branch(graph, liver)
    nearest, distance = found.edge[found.nearest] + 1, found.distance
    labels = np.zeros(np.asarray(liver.voxel_data).shape, np.uint16)
    labels[tuple(found.voxels.T)] = nearest

    count = len(graph.edges)
    own = np.bincount(nearest, minlength=count + 1)[1:] * found.voxel_ml
    subtree = own.copy()
    position = {e.id: i for i, e in enumerate(graph.edges)}
    for i in reversed(range(count)):                       # children come after parents
        if graph.edges[i].parent:
            subtree[position[graph.edges[i].parent]] += subtree[i]
    order = np.argsort(nearest, kind="stable")
    groups = np.split(distance[order], np.searchsorted(nearest[order], np.arange(2, count + 1)))
    rows = [dict(edge=e.id, label=i + 1, territory_ml=round(float(own[i]), 3),
                 subtree_ml=round(float(subtree[i]), 3),
                 median_distance_mm=round(float(np.median(d)), 1) if len(d) else None,
                 max_distance_mm=round(float(d.max()), 1) if len(d) else None)
            for i, (e, d) in enumerate(zip(graph.edges, groups))]

    warnings = []
    if graph.disconnected:
        warnings.append(f"{len(graph.disconnected)} disconnected vessel piece(s) are not in the "
                        "graph; their tissue was given to other branches.")
    if graph.kind == "hepatic":
        warnings.append("Segment I drains mostly through short veins straight into the IVC, "
                        "often invisible on CT: its drainage territory is unreliable.")
    kind = "portal supply" if graph.kind == "portal" else "hepatic drainage"
    return Territories(kind, MedicalVolume(labels, liver.spacing, liver.origin, liver.direction),
                       rows, warnings=warnings)
