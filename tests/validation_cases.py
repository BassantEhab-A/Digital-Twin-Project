"""The cases A2's conservation and partitioning sweeps share.

Sixty combinations - four cutting methods, five direction frames, three liver
mask shapes - described once here so that both sweeps run over exactly the same
geometry and neither can be quietly narrowed.

Nothing in this module is an expectation: it builds a production cut and the
independent reference classification of the same numbers, and hands both to the
test. Keeping the two side by side is the point - the same point, the same
normal, the same millimetres, one read by the engine's float32 affine shortcut
and the other by a dense float64 grid.

The masks all have a volume that can be written down: 480 voxels for the full
box, 432 for the L (the box less a 4 x 4 x 3 notch), 120 for the two blobs
(two 5 x 4 x 3 boxes that never touch).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.resection_module.cutting_plane import CuttingPlane
from src.resection_module.geometry import grid_box, with_voxel_data, crop_to_bbox
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_geometry import (
    BezierCut,
    MultiPlaneCut,
    SplineCut,
)
from synthetic import box_mask, l_mask, make_volume, two_blob_mask
import validation_reference as ref

SHAPE = (10, 8, 6)                 # (Z, Y, X)
SPACING = (1.0, 1.5, 2.0)          # (X, Y, Z)
ORIGIN = (3.0, -2.0, 5.0)
BOX = grid_box(SHAPE)

# Mask factories and the voxel counts they are defined by.
MASKS = {
    "box": (box_mask(SHAPE, 0, 9, 0, 7, 0, 5), 10 * 8 * 6),
    "l": (l_mask(SHAPE, (0, 9, 0, 7, 0, 5), (6, 9, 4, 7, 3, 5)),
          10 * 8 * 6 - 4 * 4 * 3),
    "two": (two_blob_mask(SHAPE, (0, 4, 0, 3, 0, 2), (5, 9, 4, 7, 3, 5)),
            2 * 5 * 4 * 3),
}

FRAMES = {
    "identity": (1, 0, 0, 0, 1, 0, 0, 0, 1),
    "mirrored": tuple(ref.mirrored_matrix(-1, 1, 1).ravel()),
    "rz30": tuple(ref.rotation_matrix((0, 0, 1), 30).ravel()),
    "rx-20": tuple(ref.rotation_matrix((1, 0, 0), -20).ravel()),
    "rz90": tuple(ref.rotation_matrix((0, 0, 1), 90).ravel()),
}

METHODS = ("plane", "multi_plane", "spline", "bezier")

# One oblique normal, one orthogonal pair and one axis-aligned/oblique pair. The
# same three directions are used for every frame, so a frame that mishandles one
# of them cannot hide behind a friendlier direction.
OBLIQUE = (1, 2, 2)
WEDGE = ((0, 0, 1), (1, 1, 0))
ISLAND = (0, 0, 1)


@dataclass(frozen=True)
class Case:
    """One liver, one cut, and the two independent answers to that cut."""

    label: str
    engine: ResectionEngine
    cut: object
    reference: np.ndarray      # the reference classification of the same cut
    grid: ref.Grid             # the grid the reference worked on
    liver: np.ndarray          # the liver voxels the cut actually saw


def grid_of(frame: str) -> ref.Grid:
    return ref.Grid(SHAPE, SPACING, ORIGIN, FRAMES[frame])


def volume_of(frame: str):
    return make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING,
                       origin=ORIGIN, direction=FRAMES[frame])


def engine_of(frame: str, mask_name: str) -> ResectionEngine:
    ct = volume_of(frame)
    return ResectionEngine(ct, {"liver": with_voxel_data(ct, MASKS[mask_name][0])})


def _frame_extents(g: ref.Grid, liver: np.ndarray, normal):
    """(centre, anchor, half_u, half_v, half_w) of the liver in the cut's frame.

    Everything is measured in millimetres from the reference grid. The centre
    is the mean of the liver voxel centres, the half-extents are the spread
    along each of the cut's own axes, and the anchor is the liver voxel centre
    nearest that centre: an island has to be placed in tissue, and the middle
    of a liver in two pieces is a gap.
    """
    normal = ref.unit(normal)
    u_axis, v_axis = ref.in_plane_axes(normal)
    centres = g.centres_mm()[liver]
    middle = centres.mean(axis=0)
    offset = centres - middle
    anchor = centres[int(np.argmin(np.linalg.norm(offset, axis=1)))]
    spans = [np.ptp(offset @ axis) / 2.0 for axis in (u_axis, v_axis, normal)]
    return middle, anchor, *spans


def build(method: str, frame: str, mask_name: str) -> Case:
    """The engine's cut and the reference's answer for one combination."""
    g = grid_of(frame)
    liver = crop_to_bbox(MASKS[mask_name][0], BOX) > 0
    label = f"{method} / {frame} / {mask_name}"

    if method == "plane":
        centre, _, _, _, _ = _frame_extents(g, liver, OBLIQUE)
        cut = CuttingPlane(point=centre, normal=OBLIQUE)
        expected = ref.plane_removed(g, centre, OBLIQUE)
    elif method == "multi_plane":
        centre, _, _, _, _ = _frame_extents(g, liver, WEDGE[0])
        cut = MultiPlaneCut(planes=tuple(CuttingPlane(point=centre, normal=normal)
                                        for normal in WEDGE))
        expected = ref.multi_plane_removed(g, [(centre, normal) for normal in WEDGE])
    elif method == "spline":
        _, centre, half_u, half_v, half_w = _frame_extents(g, liver, ISLAND)
        radius = 0.35 * min(half_u, half_v)
        u_axis, v_axis = ref.in_plane_axes(ISLAND)
        angles = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
        points = [tuple(centre + 1.4 * radius * np.cos(a) * u_axis
                        + radius * np.sin(a) * v_axis) for a in angles]
        cut = SplineCut(normal=ISLAND, control_points=points,
                        sweep_mm=1.2 * half_w)
        expected = ref.spline_removed(g, ISLAND, points, 1.2 * half_w)
    elif method == "bezier":
        centre, _, half_u, half_v, _ = _frame_extents(g, liver, OBLIQUE)
        plane = CuttingPlane(point=centre, normal=OBLIQUE)
        bulge = 2.0
        cut = BezierCut(plane=plane, bulge_mm=bulge,
                        half_width_mm=1.5 * half_u, half_height_mm=1.5 * half_v)
        expected = ref.bezier_removed(g, centre, OBLIQUE, bulge,
                                      1.5 * half_u, 1.5 * half_v)
    else:
        raise ValueError(f"Unknown cutting method '{method}'")

    return Case(label=label, engine=engine_of(frame, mask_name), cut=cut,
                reference=expected, grid=g, liver=liver)


def case_ids():
    """Every combination, as the (method, frame, mask) name triples."""
    return [(method, frame, mask) for method in METHODS for frame in FRAMES
            for mask in MASKS]
