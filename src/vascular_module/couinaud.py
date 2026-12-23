"""Relate vascular graphs to the Couinaud segments. No Qt. Research use only.

Portal branches run INSIDE segments: length fraction of each edge per segment.
Hepatic veins run BETWEEN segments: segments adjacent to each edge.
The reason for each rule is in docs/COUINAUD_MAPPING.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from src.core.medical_volume import MedicalVolume
from src.core.geometry import Frame
from src.vascular_module.graph import VascularGraph

SEGMENTS = {i: name for i, name in enumerate(
    ("I", "II", "III", "IV", "V", "VI", "VII", "VIII"), start=1)}

ASSIGNED, AMBIGUOUS, OUTSIDE = "assigned", "ambiguous", "outside"
BETWEEN, SINGLE = "between segments", "single segment"

DOMINANT_SHARE = 0.8        # share of the in-segment length needed to assign an edge
BORDER_SHARE = 0.5          # more of its length than this along a border = ambiguous
NEAR_SHARE = 0.2            # a segment counts as a neighbour from this share of the length
VEIN_REACH_MM = 3.0         # from the wall of a hepatic vein to an adjacent segment


@dataclass
class SegmentMap:
    """The eight segment masks as one label volume (0 = none, 1..8)."""
    labels: np.ndarray
    volume: MedicalVolume               # geometry only
    warnings: list = field(default_factory=list)

    def __post_init__(self):
        self.frame = Frame(self.volume)
        self.voxel_mm = float(max(self.volume.spacing))
        self._borders = {}

    @classmethod
    def from_masks(cls, masks: dict) -> "SegmentMap":
        """masks: {1..8: MedicalVolume}. Voxels claimed twice belong to no segment."""
        if not masks or not set(masks) <= set(SEGMENTS):
            raise ValueError("Couinaud masks must be numbered 1 to 8.")
        first = next(iter(masks.values()))
        count = np.zeros(first.voxel_data.shape, np.uint8)
        labels = np.zeros_like(count)
        for number, mask in masks.items():
            if not first.geometry_matches(mask):
                raise ValueError(f"Segment {SEGMENTS[number]} is on a different voxel grid.")
            inside = np.asarray(mask.voxel_data) > 0
            count += inside
            labels[inside] = number
        labels[count > 1] = 0
        if not labels.any():
            raise ValueError("All Couinaud masks are empty.")
        warnings = []
        if (count > 1).any():
            warnings.append(f"{int((count > 1).sum())} voxels lie in two segments and were left "
                            "unassigned.")
        missing = [SEGMENTS[n] for n in SEGMENTS if not (labels == n).any()]
        if missing:
            warnings.append(f"No mask for segment {', '.join(missing)}: branches there are "
                            "reported as outside or as part of a neighbour.")
        return cls(labels, first, warnings)

    def distances(self, points_lps) -> np.ndarray:
        """(points, 8): mm from each point to each segment, 0 inside, inf if absent."""
        points_lps = np.asarray(points_lps, float)
        here = self.frame.sample(self.labels, points_lps)
        points = self.frame.mm(points_lps)
        result = np.full((len(points), 8), np.inf)
        for number in SEGMENTS:
            if number not in self._borders:
                # The nearest voxel of a segment, seen from outside, is on its surface.
                self._borders[number] = None
                box = ndimage.find_objects((self.labels == number).astype(np.uint8))
                if box:
                    mask = np.pad(self.labels[box[0]] == number, 1)
                    voxels = np.argwhere(mask & ~ndimage.binary_erosion(mask)) - 1
                    voxels += [s.start for s in box[0]]
                    self._borders[number] = cKDTree(voxels * self.frame.spacing)
            tree = self._borders[number]
            if tree is not None:
                result[:, number - 1] = np.where(here == number, 0.0, tree.query(points)[0])
        return result


def split_line(centerline_lps, step_mm):
    """Midpoints and lengths of pieces at most `step_mm` long along a polyline."""
    line = np.asarray(centerline_lps, float)
    mids, lengths = [], []
    for a, b in zip(line[:-1], line[1:]):
        length = float(np.linalg.norm(b - a))
        if length == 0:
            continue
        n = max(int(np.ceil(length / step_mm)), 1)
        mids.append(a + (np.arange(n)[:, None] + 0.5) / n * (b - a))
        lengths.append(np.full(n, length / n))
    if not mids:
        raise ValueError("An edge has no length.")
    return np.concatenate(mids), np.concatenate(lengths)


def _by_segment(values) -> dict:
    """{'V': 0.75, ...}: largest first, zeros left out."""
    order = np.argsort(-np.asarray(values), kind="stable")
    return {SEGMENTS[int(i) + 1]: round(float(values[i]), 3) for i in order if values[i] >= 5e-4}


def map_portal_edges(graph: VascularGraph, segments: SegmentMap) -> list:
    """Length fraction of every portal edge inside each segment, and its status.

    assigned : one segment holds DOMINANT_SHARE of the length lying in segments
    ambiguous: no such segment, or the edge follows a border so closely that an
               error of one voxel in the masks could change the answer
    outside  : most of the edge is in no segment (portal trunk, hilum)
    """
    _expect(graph, "portal")
    rows = []
    for edge in graph.edges:
        points, length = split_line(edge.centerline_lps, _step(segments))
        weight = length / length.sum()
        here = segments.frame.sample(segments.labels, points)
        fractions = np.bincount(here, weights=weight, minlength=9)
        outside, fractions = float(fractions[0]), fractions[1:]
        row = dict(edge=edge.id, status=OUTSIDE, segment=None, fractions=_by_segment(fractions),
                   outside_fraction=round(outside, 3), candidates=[], reasons=[])
        rows.append(row)
        if outside > 0.5:
            continue
        near = segments.distances(points) <= segments.voxel_mm
        inside = here > 0
        in_length = weight[inside].sum()
        share = float(fractions.max()) / in_length
        border = float(weight[inside & (near.sum(axis=1) > 1)].sum()) / in_length
        if share < DOMINANT_SHARE:
            row["reasons"].append("spans several segments")
        if border > BORDER_SHARE:
            row["reasons"].append("follows a segment border")
        if row["reasons"]:
            row["status"] = AMBIGUOUS
            near_share = weight @ near
            top = int(fractions.argmax())
            row["candidates"] = [s for s in _by_segment(near_share)
                                 if near_share[_index(s)] >= NEAR_SHARE or _index(s) == top]
        else:
            row["status"], row["segment"] = ASSIGNED, SEGMENTS[int(fractions.argmax()) + 1]
    return rows


def map_hepatic_edges(graph: VascularGraph, segments: SegmentMap,
                      reach_mm: float = VEIN_REACH_MM) -> list:
    """Segments adjacent to every hepatic vein edge.

    A segment is adjacent where it comes within `reach_mm` (at least one
    coarsest voxel) of the vein WALL. It is listed if that holds along
    NEAR_SHARE of the edge, so that a mere touch at one end does not count.
    """
    _expect(graph, "hepatic")
    reach = max(float(reach_mm), segments.voxel_mm)
    rows = []
    for edge in graph.edges:
        points, length = split_line(edge.centerline_lps, _step(segments))
        near = segments.distances(points) <= 0.5 * edge.mean_diameter_mm + reach
        share = (length / length.sum()) @ near
        share[share < NEAR_SHARE] = 0.0
        adjacent = _by_segment(share)
        status = BETWEEN if len(adjacent) > 1 else SINGLE if adjacent else OUTSIDE
        rows.append(dict(edge=edge.id, status=status, adjacent_segments=list(adjacent),
                         adjacent_length_fractions=adjacent))
    return rows


def _index(name) -> int:
    return list(SEGMENTS.values()).index(name)


def _step(segments) -> float:
    return 0.5 * float(min(segments.volume.spacing))


def _expect(graph, kind):
    if graph.kind != kind:
        raise ValueError(f"Expected a {kind} graph, got a {graph.kind} graph.")
