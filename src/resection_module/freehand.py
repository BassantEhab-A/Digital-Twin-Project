"""A freehand stroke on the liver surface, turned into a cutting surface.

Two gestures, two rules. Drag a line across the organ and the surface is that
line swept along the viewing direction - a planar cut. Click a loop around a
region and the surface is the island it bounds, cut straight through - the rule
3D Slicer's scissors tool follows.

Nothing here is Qt or VTK. A stroke is a list of patient millimetre points and
the answer is a `CuttingPlane` or a `SplineCut`, so every decision - what makes
a line, how a line becomes a plane, which side comes away - is testable, and
the plan report can rebuild the same cut from the numbers it stores.
"""
from __future__ import annotations

import numpy as np

from src.resection_module.cutting_plane import (
    CuttingPlane,
    in_plane_axes,
    liver_bounding_box,
    projection_range_mm,
    unit,
)
from src.resection_module.geometry import crop_to_bbox
from src.resection_module.resection_geometry import SplineCut

MIN_TRACE_POINTS = 3
MIN_POINT_SPACING_MM = 2.0       # two clicks at one place are still one click
MIN_LOOP_AREA_MM2 = 100.0        # smaller than this is a dot, not an island
SWEEP_PADDING_MM = 10.0          # the island must leave the organ, not stop in it
MIN_STROKE_LENGTH_MM = 10.0      # a line shorter than this on screen is a dot
MAX_STROKE_WAFFLE = 0.3          # a stroke that wanders this far is an area, not a line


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


# ------------------------------------------------------- a line, made planar
def plane_from_stroke(stroke, view_direction) -> CuttingPlane:
    """The plane a drawn line implies: it holds the line and runs along the view.

    A line picked off the visible surface says where to cut, not what happens
    along the viewing rays - so the rule has to be written down before the code
    picks one by accident. Here the surface is the stroke swept through the
    organ along the camera direction: it contains the view direction and fits
    the points, so the same drawing always gives the same plane.

    The fit is the least-squares line in the image plane. Project the stroke
    onto two axes perpendicular to the view, take the covariance of those
    coordinates, and the axis the points scatter least along is the normal.
    That is also what smooths a hand-drawn line: the wobble is noise around the
    fit, not part of the cut.
    """
    points = deduplicate(stroke)
    if len(points) < MIN_TRACE_POINTS:
        raise ValueError(
            f"Draw a line of at least {MIN_TRACE_POINTS} points across the liver; "
            f"got {len(points)} after points on top of each other were dropped.")

    view = unit(view_direction)
    u_axis, v_axis = in_plane_axes(view)
    centre = points.mean(axis=0)
    flat = (points - centre) @ np.stack([u_axis, v_axis], axis=1)

    variance, axes = np.linalg.eigh(flat.T @ flat / len(flat))
    across, along = axes[:, 0], axes[:, 1]
    length = float(np.ptp(flat @ along))
    if length < MIN_STROKE_LENGTH_MM:
        raise ValueError(
            f"The stroke is only {length:.0f} mm long on screen. Draw across the "
            "liver, not straight into it.")

    waffle = float(np.sqrt(max(variance[0], 0.0)))
    if waffle > length * MAX_STROKE_WAFFLE:
        raise ValueError(
            "That stroke wanders too much to be a line. Draw one stroke for a flat "
            "cut, or close a loop with the scissors for an island.")

    normal = across[0] * u_axis + across[1] * v_axis
    return CuttingPlane(point=centre, normal=normal)


def toward_smaller_side(plane: CuttingPlane, ct_volume, liver_mask) -> CuttingPlane:
    """Turn the plane so the specimen is the smaller of the two halves.

    A fitted normal has no sign of its own - the least-squares axis points
    whichever way the arithmetic felt like - so which side comes away has to
    come from the tissue, not the linear algebra. The least destructive reading
    of "cut here" is to take the smaller piece, and `flipped` lets the user ask
    for the other one.
    """
    box = liver_bounding_box(liver_mask)
    liver = crop_to_bbox(liver_mask, box) > 0
    positive = int(np.count_nonzero(liver & (plane.signed_distance_mm(ct_volume, box) > 0)))
    return plane.flipped() if positive * 2 > int(liver.sum()) else plane


def cut_from_stroke(stroke, view_direction, ct_volume, liver_mask) -> CuttingPlane:
    """The planar cut a drawn line describes, sized to the liver it divides."""
    return toward_smaller_side(plane_from_stroke(stroke, view_direction),
                               ct_volume, liver_mask)
