"""Compare an automatic vascular graph with the expert graph of the same patient.

Edge ids cannot be compared (one missing twig renumbers all of them), so the
centrelines are matched by distance and every share is weighted by length. Only
the vessels inside the liver count: the two masks stop at different places
outside it. Research use only.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from src.core.geometry import Frame
from src.vascular_module.graph import VascularGraph
from src.vascular_module.territories import sample_edges

# Two centrelines are the same vessel if they are this close, or closer than the
# expert radius (a wide lumen leaves more room for its axis). not clinical.
MATCH_MM = 3.0
MAJOR_DIAMETER_MM = 5.0         # as major_diameter_mm of the cut assessment
STEP_MM = 0.5


class _Centreline:
    def __init__(self, graph: VascularGraph, frame, liver):
        points, edge = sample_edges(graph, STEP_MM)
        step = np.linalg.norm(np.diff(points, axis=0, prepend=points[:1]), axis=1)
        step[np.r_[True, np.diff(edge) > 0]] = 0.0           # first point of each edge
        inside = frame.sample(liver, points)
        self.points, self.edge, self.weight = points[inside], edge[inside], step[inside]
        self.diameter = np.array([e.mean_diameter_mm for e in graph.edges])[self.edge]
        self.reliable = np.array([e.diameter_reliable for e in graph.edges], bool)[self.edge]

    @property
    def length(self) -> float:
        return float(self.weight.sum())


def _share(weight, chosen):
    total = float(weight.sum())
    return round(100.0 * float(weight[chosen].sum()) / total, 1) if total else None


def compare_graphs(expert: VascularGraph, automatic: VascularGraph, liver) -> dict:
    """Completeness and diameter error of `automatic`, with `expert` as reference.

    completeness_percent : expert length that the automatic graph also has
    completeness_major_percent : the same for expert vessels >= 5 mm
    extra_percent        : automatic length without an expert vessel nearby. The
                           expert mask is not complete either, so this is not
                           simply an error.
    diameter_*           : automatic - expert, one value per matched expert edge
    """
    mask = np.asarray(liver.voxel_data) > 0
    frame = Frame(liver)
    ref, auto = _Centreline(expert, frame, mask), _Centreline(automatic, frame, mask)
    out = dict(expert_length_mm=round(ref.length, 1), automatic_length_mm=round(auto.length, 1),
               completeness_percent=None, completeness_major_percent=None, extra_percent=None,
               diameter_edges=0, diameter_error_mean_mm=None, diameter_error_median_mm=None,
               diameter_error_abs_mean_mm=None)
    if not len(ref.points):
        return out
    if not len(auto.points):
        return dict(out, completeness_percent=0.0, completeness_major_percent=_share(
            ref.weight[ref.diameter >= MAJOR_DIAMETER_MM], slice(0, 0)))

    limit = np.maximum(MATCH_MM, 0.5 * ref.diameter)
    distance, nearest = cKDTree(auto.points).query(ref.points)
    matched = distance <= limit
    back, nearest_ref = cKDTree(ref.points).query(auto.points)
    major = ref.diameter >= MAJOR_DIAMETER_MM
    out.update(completeness_percent=_share(ref.weight, matched),
               completeness_major_percent=_share(ref.weight[major], matched[major]),
               extra_percent=_share(auto.weight, back > limit[nearest_ref]))

    errors = []
    for i in np.unique(ref.edge[ref.reliable]):
        here = ref.edge == i
        use = here & matched & auto.reliable[nearest]
        if ref.weight[use].sum() < 0.5 * ref.weight[here].sum() or not ref.weight[use].sum():
            continue                                          # mostly missing: no diameter
        errors.append(np.average(auto.diameter[nearest[use]], weights=ref.weight[use])
                      - expert.edges[i].mean_diameter_mm)
    if errors:
        out.update(diameter_edges=len(errors),
                   diameter_error_mean_mm=round(float(np.mean(errors)), 2),
                   diameter_error_median_mm=round(float(np.median(errors)), 2),
                   diameter_error_abs_mean_mm=round(float(np.mean(np.abs(errors))), 2))
    return out


def centreline_in_mask(graph: VascularGraph, mask, liver):
    """Share (%) of the centreline inside the liver that lies in a vessel mask.

    For masks that cannot give a graph of their own (liver_vessels mixes both systems).
    """
    if not liver.geometry_matches(mask):
        raise ValueError("The vessel mask is not on the grid of the liver mask.")
    frame = Frame(liver)
    line = _Centreline(graph, frame, np.asarray(liver.voxel_data) > 0)
    return _share(line.weight, frame.sample(np.asarray(mask.voxel_data) > 0, line.points))
