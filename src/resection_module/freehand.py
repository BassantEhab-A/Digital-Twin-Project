"""A freehand trace on the liver surface, turned into an island.

Click a loop around a region on the capsule and the cutting surface is the
island the loop bounds, swept straight through the organ along the viewing
direction - the rule 3D Slicer's scissors tool follows.

Nothing here is Qt or VTK. A trace is a list of patient millimetre points and
the answer is a `SplineCut`, so every decision - what makes a loop, how big the
loop must be, how far the island sweeps - is testable, and the plan report can
rebuild the same cut from the numbers it stores.
"""
from __future__ import annotations

import numpy as np

from src.resection_module.cutting_plane import (
    in_plane_axes,
    liver_bounding_box,
    projection_range_mm,
    unit,
)
from src.resection_module.resection_geometry import SplineCut

MIN_TRACE_POINTS = 3
MIN_POINT_SPACING_MM = 2.0       # two clicks at one place are still one click
MIN_LOOP_AREA_MM2 = 100.0        # smaller than this is a dot, not an island
SWEEP_PADDING_MM = 10.0          # the island must leave the organ, not stop in it


def view_direction(camera_position, focal_point) -> np.ndarray:
    """The unit direction the camera looks along, which is what a trace cuts by."""
    direction = (np.asarray(focal_point, dtype=float)
                 - np.asarray(camera_position, dtype=float))
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        raise ValueError("The camera sits on its focal point, so it has no viewing direction")
    return direction / length


def deduplicate(trace, min_spacing_mm: float = MIN_POINT_SPACING_MM) -> np.ndarray:
    """The trace in the order it was drawn, without clicks on top of each other.

    Two identical control points side by side leave a Catmull-Rom loop with no
    tangent there, and the island it bounds is not the one the user drew. A
    trace that ends where it started loses its last point for the same reason:
    the loop is closed already.
    """
    points = np.asarray(trace, dtype=float).reshape(-1, 3)
    kept = []
    for point in points:
        if kept and np.linalg.norm(point - kept[-1]) < min_spacing_mm:
            continue
        kept.append(point)
    if len(kept) > 1 and np.linalg.norm(kept[-1] - kept[0]) < min_spacing_mm:
        kept.pop()
    return np.asarray(kept, dtype=float).reshape(-1, 3)


def loop_area_mm2(points, normal) -> float:
    """The area the trace encloses in the plane `normal` defines.

    The signed shoelace sum, so a figure of eight cancels towards zero and
    reports itself as the non-island it is - which is also what the even-odd
    test in `SplineCut.removes` would cut.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    u_axis, v_axis = in_plane_axes(unit(normal))
    flat = (points - points.mean(axis=0)) @ np.stack([u_axis, v_axis], axis=1)
    u, v = flat[:, 0], flat[:, 1]
    return float(abs(0.5 * np.sum(u * np.roll(v, -1) - np.roll(u, -1) * v)))


def through_liver_sweep(ct_volume, liver_mask, normal,
                        padding_mm: float = SWEEP_PADDING_MM) -> float:
    """How far the island has to travel to be a cut and not a dent.

    A traced loop lies on the capsule at the near side of the organ, so the
    island is swept across everything the liver projects along the viewing
    direction: the bounding box bounds every voxel, so this is exact.
    """
    low, high = projection_range_mm(ct_volume, liver_mask, unit(normal))
    return float(high - low) + 2.0 * float(padding_mm)


def cut_from_trace(trace, normal, ct_volume, liver_mask,
                   samples_per_segment: int = 8,
                   min_area_mm2: float = MIN_LOOP_AREA_MM2) -> SplineCut:
    """The cutting surface a trace describes, or the reason it does not.

    The control points are the clicks; `SplineCut` projects them onto the plane
    through their own centroid, which is why a hand-made loop along the capsule
    still becomes a straight-sided island instead of a twisted one.
    """
    points = deduplicate(trace)
    if len(points) < MIN_TRACE_POINTS:
        raise ValueError(
            f"Trace at least {MIN_TRACE_POINTS} points on the liver surface; got "
            f"{len(points)} after clicks on top of each other were dropped.")

    normal = unit(normal)
    area = loop_area_mm2(points, normal)
    if area < min_area_mm2:
        raise ValueError(
            f"The trace encloses only {area:.0f} mm². Draw a loop around the "
            "region to take, not a line across it.")

    return SplineCut(normal=normal, control_points=points,
                     sweep_mm=through_liver_sweep(ct_volume, liver_mask, normal),
                     samples_per_segment=samples_per_segment)

