"""Advanced cutting surfaces - plan Stage 5.

Three methods beyond the flat plane, and each is still just a :class:`Cut`: the
engine, the volumetry and the viewer need no new branches, because every method
answers `removes()` and inherits a signed distance to its own surface, which is
what the safety-margin band and the resectogram read.

* :class:`MultiPlaneCut` - the union of several half-spaces: a wedge, or a
  two-step resection following two planes.
* :class:`SplineCut` - a closed spline loop in a plane swept along its normal:
  the "core this lesion out" island resection.
* :class:`BezierCut` - the flat plane deformed by a curved surface, so the cut
  can follow a vessel rather than slice through it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.medical_volume import MedicalVolume
from src.resection_module.cutting_plane import Cut, CuttingPlane, in_plane_axes, unit
from src.resection_module.geometry import BoundingBox, affine_values, axis_affine

# A swept island has to be long enough in both directions to reach past the
# tissue it cores out; the UI exposes it as one "depth" control.
DEFAULT_SWEEP_MM = 80.0


# --------------------------------------------------------------- spline maths
def catmull_rom_closed(points_2d, samples_per_segment: int = 8) -> np.ndarray:
    """Uniform Catmull-Rom samples through a closed 2-D polyline.

    The curve passes through every control point, which is what makes a hand-
    placed loop behave: the surgeon's click stays on the boundary.
    """
    points = np.asarray(points_2d, dtype=float)
    if len(points) < 3:
        raise ValueError("A closed spline needs at least three control points")

    pieces = []
    for index in range(len(points)):
        p0 = points[index - 1]
        p1 = points[index]
        p2 = points[(index + 1) % len(points)]
        p3 = points[(index + 2) % len(points)]
        t = np.linspace(0.0, 1.0, int(samples_per_segment), endpoint=False)[:, None]
        pieces.append(0.5 * (
            2 * p1
            + (-p0 + p2) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3
        ))
    return np.concatenate(pieces)


def inside_polygon(u: np.ndarray, v: np.ndarray, polygon) -> np.ndarray:
    """Even-odd point-in-polygon test on two same-shaped arrays of coordinates."""
    polygon = np.asarray(polygon, dtype=float)
    inside = np.zeros(u.shape, dtype=bool)

    for (u0, v0), (u1, v1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if v0 == v1:
            continue                       # horizontal edge: never a crossing
        straddles = (v0 > v) != (v1 > v)
        crossing_u = (u1 - u0) * (v - v0) / (v1 - v0) + u0
        inside ^= straddles & (u < crossing_u)
    return inside


# ------------------------------------------------------------------- the cuts
@dataclass(frozen=True)
class MultiPlaneCut(Cut):
    """Two or more planes whose specimen sides are removed together.

    With one plane this is a plain cut; with two it is the two-step resection
    where the remnant is bounded by both surfaces. The surface the margin is
    measured from is the boundary of that union, so the distance comes from the
    generic region map in :class:`Cut` rather than from any one plane.
    """

    planes: tuple

    def __post_init__(self):
        planes = tuple(self.planes)
        if len(planes) < 2:
            raise ValueError("A multi-plane cut needs at least two planes")
        object.__setattr__(self, "planes", planes)

    @property
    def label(self) -> str:
        return f"{len(self.planes)} cutting planes"

    def frame(self) -> tuple:
        """The first plane's frame: the wedge is read from that side."""
        return self.planes[0].frame()

    def removes(self, volume: MedicalVolume, bbox: BoundingBox) -> np.ndarray:
        return np.logical_or.reduce([plane.removes(volume, bbox)
                                     for plane in self.planes])

    def parameters(self) -> dict:
        return {
            "method": "multi_plane",
            "planes": [plane.parameters() for plane in self.planes],
        }

    @classmethod
    def from_parameters(cls, parameters: dict) -> "MultiPlaneCut":
        return cls(planes=tuple(
            CuttingPlane.from_parameters(plane) for plane in parameters["planes"]))


@dataclass(frozen=True)
class SplineCut(Cut):
    """A closed spline loop, swept `sweep_mm` along its own normal.

    The loop is planar by construction: the control points are projected onto
    the plane through their centroid, so a slightly wobbly hand-made loop still
    produces a straight-sided island instead of a twisted one.
    """

    normal: tuple
    control_points: tuple           # patient mm, ordered around the loop
    sweep_mm: float = DEFAULT_SWEEP_MM
    samples_per_segment: int = 8

    def __post_init__(self):
        points = np.asarray(self.control_points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
            raise ValueError(
                "A spline cut needs at least three (x, y, z) control points, got "
                f"{self.control_points}")
        if not np.all(np.isfinite(points)) or self.sweep_mm <= 0:
            raise ValueError("Spline control points must be finite and the sweep positive")
        object.__setattr__(self, "control_points", tuple(map(tuple, points)))
        object.__setattr__(self, "normal", tuple(float(v) for v in unit(self.normal)))

    @property
    def label(self) -> str:
        return "Spline island"

    def frame(self) -> tuple:
        """Straight down the loop's own plane, so the island opens flat."""
        return tuple(self.centre_mm), self.normal

    @property
    def centre_mm(self) -> np.ndarray:
        points = np.asarray(self.control_points, dtype=float)
        return points.mean(axis=0)

    def loop_uv(self) -> np.ndarray:
        """The smoothed closed loop, in the plane's own (u, v) millimetres."""
        normal = self.normal_array
        u_axis, v_axis = in_plane_axes(normal)
        centre = self.centre_mm
        offset = np.asarray(self.control_points, dtype=float) - centre
        flat = np.stack([offset @ u_axis, offset @ v_axis], axis=1)
        return catmull_rom_closed(flat, self.samples_per_segment)

    @property
    def normal_array(self) -> np.ndarray:
        return np.asarray(self.normal, dtype=float)

    def _coordinates(self, volume, bbox):
        normal = self.normal_array
        u_axis, v_axis = in_plane_axes(normal)
        centre = self.centre_mm
        return (
            affine_values(axis_affine(volume, u_axis, centre), bbox),
            affine_values(axis_affine(volume, v_axis, centre), bbox),
            affine_values(axis_affine(volume, normal, centre), bbox),
        )

    def removes(self, volume: MedicalVolume, bbox: BoundingBox) -> np.ndarray:
        u, v, w = self._coordinates(volume, bbox)
        inside = inside_polygon(u, v, self.loop_uv())
        return inside & (np.abs(w) <= 0.5 * float(self.sweep_mm))

    def parameters(self) -> dict:
        return {
            "method": "spline",
            "normal": [float(v) for v in self.normal],
            "control_points_mm": [[float(p) for p in point]
                                  for point in self.control_points],
            "sweep_mm": float(self.sweep_mm),
            "samples_per_segment": int(self.samples_per_segment),
        }

    @classmethod
    def from_parameters(cls, parameters: dict) -> "SplineCut":
        return cls(normal=parameters["normal"],
                   control_points=parameters["control_points_mm"],
                   sweep_mm=parameters["sweep_mm"],
                   samples_per_segment=parameters.get("samples_per_segment", 8))

    @classmethod
    def ellipse(cls, point, normal, radius_mm, sweep_mm: float = DEFAULT_SWEEP_MM,
                elongation: float = 1.0, control_points: int = 8) -> "SplineCut":
        """A ready-made loop centred on `point` - what the UI starts from.

        Eight control points sampled on an ellipse become, after the spline
        interpolation, a smooth closed curve that is close to the ellipse and
        still editable point by point.
        """
        if radius_mm <= 0:
            raise ValueError("The spline radius must be positive")
        u_axis, v_axis = in_plane_axes(unit(normal))
        angles = np.linspace(0.0, 2 * np.pi, int(control_points), endpoint=False)
        centre = np.asarray(point, dtype=float)
        radius = float(radius_mm)
        points = [
            centre + (radius * elongation * np.cos(a)) * u_axis
                  + (radius * np.sin(a)) * v_axis
            for a in angles
        ]
        return cls(normal=normal, control_points=points, sweep_mm=sweep_mm)


@dataclass(frozen=True)
class BezierCut(Cut):
    """A flat plane pushed out by a curved, bicubic surface.

    The control net is zero on its border and `bulge_mm` in its middle, which
    makes the height field the separable product of two cubic Bernstein
    curves: exactly a bicubic Bezier patch, evaluated without building a
    per-voxel basis, and flat (h = 0) outside the control rectangle so the
    surface joins the base plane and still partitions the whole liver.
    """

    plane: CuttingPlane
    bulge_mm: float = 0.0
    half_width_mm: float = 60.0
    half_height_mm: float = 60.0

    def __post_init__(self):
        if self.half_width_mm <= 0 or self.half_height_mm <= 0:
            raise ValueError("The Bezier patch needs positive half-sizes")

    @property
    def label(self) -> str:
        return "Curved surface" if self.bulge_mm else "Flat plane"

    def frame(self) -> tuple:
        """The base plane: the patch is its deformation, seen from above."""
        return self.plane.frame()

    def signed_distance_mm(self, volume: MedicalVolume,
                           bbox: BoundingBox) -> np.ndarray:
        """How far each voxel centre sits past the surface, along the normal."""
        u_axis, v_axis = in_plane_axes(self.plane.normal_array)
        reference = self.plane.point
        height = affine_values(axis_affine(volume, self.plane.normal_array, reference),
                               bbox)
        if not self.bulge_mm:
            return height

        u = affine_values(axis_affine(volume, u_axis, reference), bbox)
        v = affine_values(axis_affine(volume, v_axis, reference), bbox)
        inside_patch = (np.abs(u) <= self.half_width_mm) & (np.abs(v) <= self.half_height_mm)

        # s(t) = 3t(1 - t) is the sum of the two inner cubic Bernstein
        # polynomials, so s(u) * s(v) * bulge is the patch itself.
        t = np.clip((u[inside_patch] / self.half_width_mm + 1.0) * 0.5, 0.0, 1.0)
        s = np.clip((v[inside_patch] / self.half_height_mm + 1.0) * 0.5, 0.0, 1.0)
        bump = (3.0 * t * (1.0 - t)) * (3.0 * s * (1.0 - s)) * float(self.bulge_mm)
        height[inside_patch] -= bump.astype(np.float32)
        return height

    def removes(self, volume: MedicalVolume, bbox: BoundingBox) -> np.ndarray:
        return self.signed_distance_mm(volume, bbox) > 0.0

    def parameters(self) -> dict:
        return {
            "method": "bezier",
            "plane": self.plane.parameters(),
            "bulge_mm": float(self.bulge_mm),
            "half_width_mm": float(self.half_width_mm),
            "half_height_mm": float(self.half_height_mm),
        }

    @classmethod
    def from_parameters(cls, parameters: dict) -> "BezierCut":
        return cls(
            plane=CuttingPlane.from_parameters(parameters["plane"]),
            bulge_mm=parameters["bulge_mm"],
            half_width_mm=parameters["half_width_mm"],
            half_height_mm=parameters["half_height_mm"],
        )


CUT_TYPES = {
    "plane": CuttingPlane,
    "multi_plane": MultiPlaneCut,
    "spline": SplineCut,
    "bezier": BezierCut,
}


def cut_from_parameters(parameters: dict) -> Cut:
    """Rebuild a stored cut: a report is only reproducible if its geometry is."""
    try:
        cut_type = CUT_TYPES[parameters["method"]]
    except KeyError:
        raise ValueError(
            f"Unknown cutting method '{parameters.get('method')}'; "
            f"expected one of {', '.join(CUT_TYPES)}") from None
    return cut_type.from_parameters(parameters)
