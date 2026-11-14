"""A2's distance experiment: a specimen of known size, markers at known
distances, and four independent answers to "how far is it to the cut?".

`Cut.signed_distance_mm` is the one number every safety measurement is built
from - the margin band, the structure report, the resectogram - and none of them
can be trusted further than it is accurate. Accuracy has to be measured against
something that is not itself a distance computed by the code, so every figure in
this experiment is stated four ways:

    L0  designed    the perpendicular distance from the *continuous* structure -
                    a sphere of known radius - to the *mathematical* cutting
                    surface. Written from the geometry, in float64.
    L1  centres     the same perpendicular distance, from the voxel centres the
                    mask actually contains.
    L2  digitised   the distance from those centres to the nearest voxel of the
                    opposite class in the digitised specimen, found by brute
                    force on the grid itself.
    L3  production  what the code reports.

The three steps between them name three different causes. L0 -> L1 is the
structure's own voxelisation; L1 -> L2 is the surface's; L2 -> L3 is the distance
transform's approximation, along with the crop the transform happens to be
computed on. The first two can only ever *increase* a distance - a voxel
centre of a class is never nearer to the other class than that class's boundary
is - so a negative one is a finding, not noise. The third can go either way.

A fourth term is neither discretisation nor round-off: `BezierCut` stores the
offset along the frame normal, not the perpendicular distance to the surface it
deformed, so its answer differs from L0 by an amount that a finer grid does not
remove. That is a decision about what "distance to this surface" means, and it is
measured separately for that reason - at the bump's steepest flank, because at its
flat top the two distances coincide and the term cannot show itself. A surface
that computes no distance of its own - the wedge and the island, which are both
left to a distance transform of their voxelised region - has no definition term,
and reports a nan instead of pretending to.

Every marker is verified before it is measured: its designed distance is
re-derived from a dense point cloud of the surface, and its voxels are counted on
both sides of the specimen, so a mis-placement fails the run instead of quietly
becoming a data point. A design the specimen cannot hold - a clearance with no
room in the organ, an island smaller than the marker plus the gap - is reported as
skipped, which is a limitation of the geometry rather than a fault in the code.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.medical_volume import MedicalVolume
from src.resection_module.cutting_plane import CuttingPlane
from src.resection_module.distance_maps import compute_distance_maps
from src.resection_module.geometry import (
    bounding_box,
    crop_to_bbox,
    grid_box,
    with_voxel_data,
)
from src.resection_module.resection_geometry import (
    BezierCut,
    MultiPlaneCut,
    SplineCut,
)
from src.resection_module.safety_margin import structure_margins
from validation_cases import FRAMES
import validation_reference as ref

# ---------------------------------------------------------------- the specimen
# Known physical dimensions, so "5 mm from the cut" means the same thing at
# every resolution: the liver is always this box and only its sampling changes.
LIVER_EXTENT_MM = (45.0, 36.0, 30.0)         # (X, Y, Z)
ORIGIN = (3.0, -2.0, 5.0)

# Two isotropic resolutions and two anisotropic ones: the pair of axes the
# accuracy question is actually about.
SPACINGS = {
    "iso-1.0": (1.0, 1.0, 1.0),
    "iso-2.0": (2.0, 2.0, 2.0),
    "aniso-0.8x3": (0.8, 0.8, 3.0),
    "aniso-1.5x6": (1.5, 1.5, 6.0),
}

# The neighbourhood the distance maps - and therefore every margin measurement -
# are computed on. Bigger than any designed gap plus the marker radius, so the
# crop never clips a structure being measured.
MAP_MARGIN_MM = 14.0

MARKER_RADIUS_MM = 2.5

# Designed perpendicular clearances, and the three placements every one of them
# is tried at. An island is finite, so a specimen-side marker has to fit inside
# it: hence a shorter list for that side.
GAPS_MM = (5.0, 2.0, 1.0, 0.5, 0.2)
SPECIMEN_GAPS_MM = (2.0, 1.0, 0.5, 0.2)
CROSSING_GAP_MM = -1.5
SIDES = ("remnant", "specimen", "crossing")

# The margin the verdicts are asked about. Deliberately not one of the designed
# clearances: a marker exactly on the threshold answers a question about
# `<=` versus `<`, not about distance.
MARGIN_MM = 3.0

# How far a dense point cloud of a surface may sit from the analytic reference
# before the two are said to disagree. At 0.08 mm sampling the worst point-to-
# sample error on a flat face is 0.057 mm; this is 2.5 times that.
PLACEMENT_TOLERANCE_MM = 0.15
CLOUD_STEP_MM = 0.08
CLOUD_RADIUS_MM = 8.0
# A voxel centre this close to the surface is *on* it: both float64 reference and
# the float32 production field are answering a question with no right answer, so
# the placement is allowed to disagree there and says so instead.
TIE_TOLERANCE_MM = 1e-9

# The curved surface of the Bezier case: a 6 mm bump over a 20 x 20 mm patch.
BEZIER_BULGE_MM = 6.0
BEZIER_HALF_MM = 10.0
# The island of the spline case.
ISLAND_RADIUS_MM = 5.0
ISLAND_SWEEP_MM = 12.0
# How far along the second face the wedge's anchor sits. The boundary of a union
# of half-spaces includes *both* faces, so a marker that is `radius + gap` from
# the one it faces is only really that far from the cut if it is further than
# that from the other one too - which this offset has to exceed.
WEDGE_ANCHOR_OFFSET_MM = MARKER_RADIUS_MM + max(GAPS_MM) + 2.0

AXIAL_NORMAL = (0, 0, 1)
OBLIQUE_NORMAL = (1, 2, 2)

GEOMETRIES = ("plane", "bezier", "wedge", "island")

# Where on each surface a marker is placed. A flat plane has one kind of point;
# the other three geometries are only really tested when the marker faces the
# part of them that makes the distance interesting: the flank rather than the top
# of the bump, the edge where two faces meet rather than either face, and the cap
# of the swept island as well as its wall.
LOCATIONS = {"plane": ("face",), "bezier": ("apex", "flank"),
             "wedge": ("face", "ridge"), "island": ("wall", "cap")}

# Which sides a location is worth placing a marker at. Only the quadrant past
# *both* faces of a wedge is nearer the edge than either face, so the ridge is a
# specimen-side design; from the remnant side the edge is not the nearest part of
# the surface at all, and the face location already measures that.
SIDES_FOR = {("wedge", "ridge"): ("specimen",)}


def sides_for(kind: str, location: str):
    return SIDES_FOR.get((kind, location), SIDES)

# Channel keys, from `distance_maps.CHANNEL_STRUCTURES`.
STRUCTURE_KEYS = ("liver_tumor", "liver_vessels", "portal_vein_and_splenic_vein")
STRUCTURE_CHANNELS = ("tumor", "hepatic_veins", "portal_veins")


# ------------------------------------------------------------- the height field
def bezier_bump(u, v, half_width_mm: float, half_height_mm: float,
                bulge_mm: float) -> np.ndarray:
    """The bicubic patch as a separable Bernstein product, zero outside its net.

    `3t(1 - t)` is the sum of the two interior cubic Bernstein polynomials over
    t running 0..1 across the net, so the product of the two is the surface: 0 on
    every border, 9/16 of the bulge at the centre.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    inside = (np.abs(u) <= half_width_mm) & (np.abs(v) <= half_height_mm)
    t = (np.clip(u / half_width_mm, -1.0, 1.0) + 1.0) * 0.5
    s = (np.clip(v / half_height_mm, -1.0, 1.0) + 1.0) * 0.5
    return np.where(inside, 9.0 * t * (1.0 - t) * s * (1.0 - s) * float(bulge_mm),
                    0.0)


def signed_distance_2d_to_polygon(points_uv, polygon) -> np.ndarray:
    """Signed 2-D distance to a closed polygon: negative inside, in millimetres.

    Nearest point on each edge, then the even-odd rule for the sign. Written here
    rather than imported so the reference for a *distance* is not the reference
    for a *classification*.
    """
    points = np.atleast_2d(np.asarray(points_uv, dtype=float))
    polygon = np.asarray(polygon, dtype=float)

    nearest = np.full(len(points), np.inf)
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = end - start
        along = np.clip(((points - start) @ edge) / (edge @ edge), 0.0, 1.0)
        foot = start + along[:, None] * edge
        nearest = np.minimum(nearest, np.linalg.norm(points - foot, axis=-1))
    return np.where(ref.inside_polygon(points[:, 0], points[:, 1], polygon),
                    -nearest, nearest)


# ------------------------------------------------------------ the four surfaces
class ReferenceSurface:
    """One mathematical cutting surface, and the honest distances to it.

    Subclasses answer three questions without ever calling the code under test:
    the perpendicular distance from a point to the surface, which side of it the
    point is on, and a dense point cloud of the surface for verification.
    """

    def __init__(self, point, normal):
        self.point = np.asarray(point, dtype=float)
        self.normal = ref.unit(normal)
        self.u_axis, self.v_axis = ref.in_plane_axes(self.normal)
        self.kind = ""            # the three labels below are set by `surface`
        self.tilt = ""
        self.location = "face"
        self._region = None       # `region_mask`, memoised per surface

    def coordinates(self, points):
        """(u, v, w) millimetres of every point in the surface's own frame."""
        offset = np.atleast_2d(np.asarray(points, dtype=float)) - self.point
        return tuple(np.atleast_1d(offset @ axis)
                     for axis in (self.u_axis, self.v_axis, self.normal))

    # -- the three questions -------------------------------------------------
    def perpendicular_mm(self, points) -> np.ndarray:
        raise NotImplementedError

    def in_specimen(self, points) -> np.ndarray:
        raise NotImplementedError

    def cloud(self, around) -> np.ndarray:
        """Surface points within `CLOUD_RADIUS_MM` of `around`, densely sampled."""
        raise NotImplementedError

    def anchor(self) -> tuple:
        """(a point on the surface, the unit direction toward the specimen)."""
        raise NotImplementedError

    # -- the fourth: what the production field actually means ----------------
    def definition_mm(self, points) -> np.ndarray:
        """The signed quantity the production code stores, positive = specimen.

        Only a surface whose class computes its own distance has an answer here:
        for a plane it is the perpendicular distance, for a deformed surface it is
        the offset along the frame normal, and the gap between that and the
        perpendicular distance is the part of the error a finer grid cannot remove.
        A region map - the wedge, the island - stores no analytic quantity at all,
        so it has no definition term and says so with a nan.
        """
        return np.full(len(np.atleast_2d(points)), np.nan)

    # -- shared --------------------------------------------------------------
    def _lattice_around(self, around, radius_mm, step_mm, plane_axes):
        """A dense lattice in `plane_axes` centred on the foot of `around`."""
        offsets = [float((np.asarray(around, dtype=float) - self.point) @ axis)
                   for axis in plane_axes]
        span = np.arange(-float(radius_mm), float(radius_mm) + 1e-9, float(step_mm))
        grid = np.meshgrid(*(offsets[axis] + span for axis in range(2)),
                           indexing="ij")
        return grid

    def cut(self):
        """The production object for the same literal geometry."""
        raise NotImplementedError

    def region_mask(self, sample):
        """The digitised specimen on `sample`'s grid, made once per surface.

        `removes` classifies every voxel independently, so one array answers both
        the placement check and the digitised distance. That matters: for a swept
        island the test is a polygon lookup per voxel, which is worth paying for
        once per grid rather than once per marker.
        """
        if self._region is None:
            self._region = np.asarray(
                self.cut().removes(sample.ct, grid_box(sample.shape))) > 0
        return self._region


class PlaneSurface(ReferenceSurface):
    def __init__(self, point, normal):
        super().__init__(point, normal)
        self._point = tuple(float(v) for v in self.point)
        self._normal = tuple(float(v) for v in self.normal)

    def definition_mm(self, points):
        """The signed offset along the normal - for a plane, the distance too."""
        return self.coordinates(points)[2]

    def perpendicular_mm(self, points):
        return np.abs(self.definition_mm(points))

    def in_specimen(self, points):
        return self.definition_mm(points) > 0.0

    def cloud(self, around):
        u, v = self._lattice_around(around, CLOUD_RADIUS_MM, CLOUD_STEP_MM,
                                    (self.u_axis, self.v_axis))
        return np.reshape(self.point + u[..., None] * self.u_axis
                          + v[..., None] * self.v_axis, (-1, 3))

    def anchor(self):
        # Off-centre in the plane, so nothing in the case is symmetric by
        # accident. The normal is the direction toward the specimen everywhere.
        foot = self.point + 6.0 * self.u_axis - 4.0 * self.v_axis
        return foot, self.normal

    def cut(self):
        return CuttingPlane(point=self._point, normal=self._normal)


class BezierSurface(ReferenceSurface):
    """A plane displaced along its own normal by the bicubic bump."""

    def __init__(self, point, normal, bulge_mm, half_size_mm):
        super().__init__(point, normal)
        self.bulge_mm = float(bulge_mm)
        self.half_width_mm = float(half_size_mm)
        self.half_height_mm = float(half_size_mm)
        self._point = tuple(float(v) for v in self.point)
        self._normal = tuple(float(v) for v in self.normal)

    def bump(self, u, v):
        return bezier_bump(u, v, self.half_width_mm, self.half_height_mm,
                           self.bulge_mm)

    def slope_mm(self, u, v):
        """(db/du, db/dv) of the patch, from the same separable form.

        `d/du [9 b f(t)] = 9 b (1 - 2t) / (2 half)` with t the 0..1 coordinate, so
        the steepest point of the bump is at t = 1/4 along one axis and its crest
        (s = 1/2) along the other - a closed form, not a finite difference of the
        surface the experiment is meant to audit.
        """
        t = (np.asarray(u, dtype=float) / self.half_width_mm + 1.0) * 0.5
        s = (np.asarray(v, dtype=float) / self.half_height_mm + 1.0) * 0.5
        b = 9.0 * self.bulge_mm
        return (b * (1.0 - 2.0 * t) * s * (1.0 - s) / (2.0 * self.half_width_mm),
                b * (1.0 - 2.0 * s) * t * (1.0 - t) / (2.0 * self.half_height_mm))

    def definition_mm(self, points):
        """Height above the *curved* surface, along the frame normal."""
        u, v, w = self.coordinates(points)
        return w - self.bump(u, v)

    def perpendicular_mm(self, points):
        """The shortest distance to the curved surface.

        Two candidates, and the smaller wins: the nearest point of the flat part
        of the surface (the plane, outside the patch), and the nearest point of
        the patch itself, found by shrinking a window around the point's own
        projection. The patch term is a genuine 2-D minimisation of
        |x - sigma(u, v)|, which is a different question from the along-normal
        offset and answers it without a gradient or a library.
        """
        u0, v0, w0 = self.coordinates(points)
        out = np.empty(len(u0), dtype=float)
        for index in range(len(u0)):
            out[index] = min(self._flat_distance(u0[index], v0[index], w0[index]),
                             self._patch_distance(u0[index], v0[index], w0[index]))
        return out

    def _flat_distance(self, u0, v0, w0) -> float:
        """Distance to the plane where the surface *is* the plane."""
        if abs(u0) >= self.half_width_mm or abs(v0) >= self.half_height_mm:
            return abs(w0)          # the perpendicular foot is on the flat part
        # Otherwise the nearest flat point is on the patch's border.
        edge = min(self.half_width_mm - abs(u0), self.half_height_mm - abs(v0))
        return float(np.hypot(w0, edge))

    def _patch_distance(self, u0, v0, w0, rounds: int = 10) -> float:
        low_u = min(float(u0), -self.half_width_mm) - 1.0
        high_u = max(float(u0), self.half_width_mm) + 1.0
        low_v = min(float(v0), -self.half_height_mm) - 1.0
        high_v = max(float(v0), self.half_height_mm) + 1.0
        us = vs = None
        best = np.inf
        for _ in range(rounds):
            us = np.linspace(low_u, high_u, 21)
            vs = np.linspace(low_v, high_v, 21)
            grid_u, grid_v = np.meshgrid(us, vs, indexing="ij")
            delta = ((u0 - grid_u) ** 2 + (v0 - grid_v) ** 2
                     + (w0 - self.bump(grid_u, grid_v)) ** 2)
            row, column = np.unravel_index(int(np.argmin(delta)), grid_u.shape)
            best = float(np.sqrt(delta[row, column]))
            step_u = (high_u - low_u) / 20.0
            step_v = (high_v - low_v) / 20.0
            low_u, high_u = us[row] - step_u, us[row] + step_u
            low_v, high_v = vs[column] - step_v, vs[column] + step_v
        return best

    def in_specimen(self, points):
        return self.definition_mm(points) > 0.0

    def cloud(self, around):
        u, v = self._lattice_around(around, CLOUD_RADIUS_MM, CLOUD_STEP_MM,
                                    (self.u_axis, self.v_axis))
        return np.reshape(self.point + u[..., None] * self.u_axis
                          + v[..., None] * self.v_axis
                          + self.bump(u, v)[..., None] * self.normal, (-1, 3))

    def anchor(self):
        """The flat top, or the steepest flank - the two points worth facing.

        At the apex the bump's gradient is zero, so the surface normal is the frame
        normal and the along-normal offset the code stores *is* the perpendicular
        distance: a marker there can only ever find the code accurate. On the flank
        the surface is tilted, the two distances part company, and the gap between
        them is what the definition term is for.
        """
        if self.location == "flank":
            u, v = -0.5 * self.half_width_mm, 0.0
            du, dv = self.slope_mm(u, v)
            foot = (self.point + u * self.u_axis + v * self.v_axis
                    + float(self.bump(np.array([u]), np.array([v]))[0]) * self.normal)
            toward = ref.unit(self.normal - float(du) * self.u_axis
                              - float(dv) * self.v_axis)
            return foot, toward
        apex = self.point + float(self.bump(np.array([0.0]), np.array([0.0]))[0]) \
            * self.normal
        return apex, self.normal

    def cut(self):
        return BezierCut(
            plane=CuttingPlane(point=self._point, normal=self._normal),
            bulge_mm=self.bulge_mm, half_width_mm=self.half_width_mm,
            half_height_mm=self.half_height_mm)


class WedgeSurface(ReferenceSurface):
    """Two perpendicular half-spaces joined: the boundary is the two faces.

    A point in the quadrant past *both* faces is nearer the edge where they meet
    than either plane is, so "distance to the cutting surface" is the hypotenuse
    there and not the smaller offset. That is the geometric fact this class exists
    to state; a distance transform of the voxelised wedge converges to the same
    answer, and the experiment checks that it does.
    """

    def __init__(self, point, normal, second_normal):
        super().__init__(point, normal)
        self.n2 = ref.unit(second_normal)
        if abs(float(self.normal @ self.n2)) > 1e-12:
            raise ValueError("This experiment's wedge has a closed form only while "
                             "its two faces are perpendicular")
        self._point = tuple(float(v) for v in self.point)
        self._first = tuple(float(v) for v in self.normal)
        self._second = tuple(float(v) for v in self.n2)

    def offsets(self, points):
        offset = np.atleast_2d(np.asarray(points, dtype=float)) - self.point
        return (np.atleast_1d(offset @ self.normal), np.atleast_1d(offset @ self.n2))

    @staticmethod
    def _face_distance(own, other) -> np.ndarray:
        """Distance to one face: the half-plane `own = 0, other <= 0`."""
        own = np.asarray(own, dtype=float)
        other = np.asarray(other, dtype=float)
        return np.where(other <= 0.0, np.abs(own), np.hypot(own, other))

    def perpendicular_mm(self, points):
        d1, d2 = self.offsets(points)
        return np.minimum(self._face_distance(d1, d2), self._face_distance(d2, d1))

    def in_specimen(self, points):
        d1, d2 = self.offsets(points)
        return (d1 > 0.0) | (d2 > 0.0)

    def cloud(self, around):
        pieces = []
        for axis_index, normal in enumerate((self.normal, self.n2)):
            u_axis, v_axis = ref.in_plane_axes(normal)
            u, v = self._lattice_around(around, CLOUD_RADIUS_MM, CLOUD_STEP_MM,
                                        (u_axis, v_axis))
            points = (self.point + u[..., None] * u_axis
                      + v[..., None] * v_axis)
            other = self.offsets(points.reshape(-1, 3))[1 - axis_index]
            pieces.append(np.reshape(points, (-1, 3))[other <= 0.0])
        return np.concatenate(pieces)

    def anchor(self):
        if self.location == "ridge":
            # On the line the two faces meet, facing along the bisector of their
            # specimen sides. A marker here is `radius + gap` from the *edge*, and
            # further than that from either face, so the distance the answer has to
            # match is the hypotenuse.
            return self.point, ref.unit(self.normal + self.n2)
        # Mid-face-1, clear of the edge: the nearest point of the boundary is
        # then unambiguously the foot of the perpendicular onto that face.
        return self.point - WEDGE_ANCHOR_OFFSET_MM * self.n2, self.normal

    def cut(self):
        return MultiPlaneCut(planes=(
            CuttingPlane(point=self._point, normal=self._first),
            CuttingPlane(point=self._point, normal=self._second)))


class IslandSurface(ReferenceSurface):
    """A closed spline loop swept along its own normal: a finite prism.

    The distance to a prism has four exact cases - inside or outside the loop,
    past the caps or between them - and each is a closed form, which is nothing
    like "take a distance transform of the voxelised island". The two agreeing is
    the measurement; the two disagreeing is the finding.
    """

    def __init__(self, point, normal, control_points, sweep_mm,
                 samples_per_segment: int = 8):
        centre = np.asarray(control_points, dtype=float).mean(axis=0)
        super().__init__(centre, normal)
        self.centre = centre
        self.control_points = np.asarray(control_points, dtype=float)
        self.sweep_mm = float(sweep_mm)
        self.samples_per_segment = int(samples_per_segment)

        offset = self.control_points - centre
        flat = np.stack([offset @ self.u_axis, offset @ self.v_axis], axis=1)
        self.loop = ref.catmull_rom_closed(flat, self.samples_per_segment)

        # The wall, as edges: their midpoints, lengths and outward normals.
        ends = np.roll(self.loop, 1, axis=0)
        self.edges = self.loop - ends
        self.midpoints = 0.5 * (self.loop + ends)
        outward = np.stack([self.edges[:, 1], -self.edges[:, 0]], axis=1)
        # Whichever way the loop runs, the normal that points away from the
        # centroid is the outward one.
        outward *= np.sign(np.sum(outward * self.midpoints, axis=1))[:, None]
        self.wall_normals = outward / np.linalg.norm(outward, axis=1)[:, None]

    def uvw(self, points):
        offset = np.atleast_2d(np.asarray(points, dtype=float)) - self.centre
        return tuple(np.atleast_1d(offset @ axis)
                     for axis in (self.u_axis, self.v_axis, self.normal))

    def in_specimen(self, points):
        u, v, w = self.uvw(points)
        return (ref.inside_polygon(u, v, self.loop)
                & (np.abs(w) <= 0.5 * self.sweep_mm))

    def perpendicular_mm(self, points):
        u, v, w = self.uvw(points)
        across = np.abs(signed_distance_2d_to_polygon(np.stack([u, v], axis=-1),
                                                      self.loop))
        half = 0.5 * self.sweep_mm
        inside_loop = ref.inside_polygon(u, v, self.loop)
        past_cap = np.maximum(np.abs(w) - half, 0.0)
        between = np.abs(w) <= half

        return np.select(
            [inside_loop & between, inside_loop & ~between,
             ~inside_loop & between],
            [np.minimum(across, half - np.abs(w)),
             past_cap,
             across],
            default=np.hypot(across, past_cap))

    def cloud(self, around):
        """Every part of the prism's boundary, densely sampled.

        The wall extruded through the whole sweep and both caps: the marker is
        placed against the wall, and the point cloud has to be able to prove that
        the caps are not nearer.
        """
        del around                      # the island is small enough to sample whole
        return self._full_cloud()

    def _full_cloud(self):
        steps = np.arange(-0.5 * self.sweep_mm, 0.5 * self.sweep_mm + 1e-9,
                          CLOUD_STEP_MM)
        wall = (self.centre + self.midpoints[:, 0][:, None] * self.u_axis
                + self.midpoints[:, 1][:, None] * self.v_axis)
        pieces = [np.ravel(wall[:, None, :] + step * self.normal).reshape(-1, 3)
                  for step in steps]
        span = np.arange(-ISLAND_RADIUS_MM - 1.0, ISLAND_RADIUS_MM + 1.0 + 1e-9,
                         CLOUD_STEP_MM)
        grid_u, grid_v = np.meshgrid(span, span, indexing="ij")
        inside = ref.inside_polygon(grid_u, grid_v, self.loop)
        cap = (self.centre + grid_u[..., None] * self.u_axis
               + grid_v[..., None] * self.v_axis)
        for height in (-0.5 * self.sweep_mm, 0.5 * self.sweep_mm):
            pieces.append((cap[inside] + height * self.normal).reshape(-1, 3))
        return np.concatenate(pieces)

    def anchor(self):
        """The middle of a cap, or the middle of the wall at the loop's blunt end.

        The direction returned is toward the specimen - into the prism - so a
        remnant-side marker sits outside the surface it faces and a specimen-side
        one inside it, both measured to that same face of the island.

        The blunt end is the one whose radius of curvature is the larger: facing
        the sharp end from the inside puts the marker past the centre of
        curvature, where the nearest point of the wall stops being the foot it was
        launched from, and that is a different experiment.
        """
        if self.location == "cap":
            return (self.centre + 0.5 * self.sweep_mm * self.normal), -self.normal
        edge = int(np.argmax(self.wall_normals[:, 1]))
        foot = (self.centre + self.midpoints[edge, 0] * self.u_axis
                + self.midpoints[edge, 1] * self.v_axis)
        outward = (self.wall_normals[edge, 0] * self.u_axis
                   + self.wall_normals[edge, 1] * self.v_axis)
        return foot, -ref.unit(outward)

    def cut(self):
        return SplineCut(
            normal=tuple(float(v) for v in self.normal),
            control_points=tuple(tuple(float(c) for c in point)
                                 for point in self.control_points),
            sweep_mm=self.sweep_mm,
            samples_per_segment=self.samples_per_segment)


# ------------------------------------------------------------------- specimen
@dataclass(frozen=True)
class Specimen:
    """One liver of known size on one grid.

    The grid is the liver plus the neighbourhood the distance maps are computed
    on, with a voxel to spare, so the box `compute_distance_maps` chooses sits
    inside it and nothing a measurement looks at is ever clipped by the array.
    """

    spacing_name: str
    frame_name: str
    spacing_xyz: tuple
    ct: MedicalVolume
    liver: np.ndarray                 # (Z, Y, X) bool, full grid
    grid: ref.Grid
    centres_mm: np.ndarray            # (Z, Y, X, 3) patient mm of every centre
    voxel_mm3: float

    @property
    def shape(self):
        return self.ct.voxel_data.shape

    def centres_of(self, mask_full) -> np.ndarray:
        """The patient mm centres of the voxels a full-grid mask claims."""
        return self.centres_mm[np.asarray(mask_full, dtype=bool)]


def specimen(spacing_name: str, frame_name: str,
             pad_mm: float = MAP_MARGIN_MM) -> Specimen:
    """A 45 x 36 x 30 mm liver, sampled at `spacing_name`, in frame `frame_name`.

    The physical organ is identical in every configuration; only the voxels
    describing it change, which is what makes "does the error shrink with
    resolution" a question this grid can answer instead of an accident of it.

    `pad_mm` is the neighbourhood carried around the liver. The distance
    experiment only needs the one it computes maps over; the downstream audit
    needs more, because it has to be able to put a structure *outside* the
    neighbourhood the production code happens to choose.
    """
    spacing = SPACINGS[spacing_name]
    # The liver box, in voxels, and the neighbourhood around it, in voxels too.
    liver_voxels = [int(np.round(extent / axis))
                    for extent, axis in zip(LIVER_EXTENT_MM, spacing)]
    pad = [int(np.ceil(pad_mm / axis)) + 1 for axis in spacing]
    shape_zyx = tuple(liver_voxels[axis] + 2 * pad[axis] for axis in (2, 1, 0))

    from synthetic import box_mask
    liver = box_mask(shape_zyx,
                     pad[0], pad[0] + liver_voxels[2] - 1,
                     pad[1], pad[1] + liver_voxels[1] - 1,
                     pad[2], pad[2] + liver_voxels[0] - 1) > 0
    grid = ref.Grid(shape_zyx, spacing, ORIGIN, FRAMES[frame_name])
    return Specimen(
        spacing_name=spacing_name, frame_name=frame_name, spacing_xyz=spacing,
        ct=MedicalVolume(np.zeros(shape_zyx, dtype=np.int16), spacing, ORIGIN,
                         FRAMES[frame_name]),
        liver=liver, grid=grid, centres_mm=grid.centres_mm(),
        voxel_mm3=float(np.prod(spacing)))


def liver_box_centre_mm(sample: Specimen) -> np.ndarray:
    """Patient mm of the centre of the liver's voxel box.

    Read off `bounding_box`, which states a definition ("the first and last index
    the mask reaches") rather than measuring anything, and converted by the
    index-to-point map the grid documents: the box is inclusive, so its far face
    is index + 1.
    """
    z0, z1, y0, y1, x0, x1 = bounding_box(sample.liver)
    return sample.ct.voxel_to_patient(
        np.array([(x0 + x1 + 1) / 2.0, (y0 + y1 + 1) / 2.0, (z0 + z1 + 1) / 2.0]))


# --------------------------------------------------------------- the surfaces
def surface(kind: str, sample: Specimen, tilt: str,
            location: str | None = None, shift_mm=None) -> ReferenceSurface:
    """The reference surface for one geometry, with its production twin.

    `tilt` picks an axis-aligned or an oblique frame normal. The oblique one is
    the case that matters: an axis-aligned plane against an axis-aligned grid
    makes every distance a slice index, which is the single arrangement where a
    mistake in the affine arithmetic has nowhere to show up.

    `shift_mm` moves the whole geometry through the patient from the liver's
    centre. The downstream audit needs it to put a cut outside the organ, so
    that the case is about what the code does with nothing to measure.
    """
    normal = AXIAL_NORMAL if tilt == "axial" else OBLIQUE_NORMAL
    centre = liver_box_centre_mm(sample)
    if shift_mm is not None:
        centre = centre + np.asarray(shift_mm, dtype=float)
    where = location or LOCATIONS[kind][0]

    if kind == "plane":
        built = PlaneSurface(centre, normal)
    elif kind == "bezier":
        built = BezierSurface(centre, normal, BEZIER_BULGE_MM, BEZIER_HALF_MM)
    elif kind == "wedge":
        built = WedgeSurface(centre, normal,
                             ref.in_plane_axes(ref.unit(normal))[0])
    elif kind == "island":
        u_axis, v_axis = ref.in_plane_axes(ref.unit(normal))
        angles = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
        points = [centre + ISLAND_RADIUS_MM * 1.4 * np.cos(a) * u_axis
                  + ISLAND_RADIUS_MM * np.sin(a) * v_axis for a in angles]
        built = IslandSurface(centre, normal, points, ISLAND_SWEEP_MM)
    else:
        raise ValueError(f"unknown geometry {kind!r}")
    if where not in LOCATIONS[kind]:
        raise ValueError(f"{kind} has no {where!r} location")
    built.kind = kind
    built.tilt = tilt
    built.location = where
    return built


# -------------------------------------------------------------------- markers
@dataclass(frozen=True)
class Marker:
    """A structure of known size, at a known clearance from the surface."""

    side: str
    gap_mm: float
    centre_mm: np.ndarray
    radius_mm: float
    mask: np.ndarray                       # (Z, Y, X) bool on the full grid
    indices_zyx: np.ndarray                # its voxels, for the crop-relative work


def digitise_sphere(centres_mm, centre_mm, radius_mm) -> np.ndarray:
    """Voxels whose centre lies inside a patient-space sphere.

    The mask a segmentation would produce for a round lesion of this size, and
    deliberately not the sphere itself: the difference between the two is the
    first error term of the experiment.
    """
    return np.linalg.norm(np.asarray(centres_mm, dtype=float)
                          - np.asarray(centre_mm, dtype=float), axis=-1) <= radius_mm


def place_marker(sample: Specimen, surf: ReferenceSurface, side: str,
                 gap_mm: float, radius_mm: float = MARKER_RADIUS_MM) -> Marker:
    """Put a marker so that its clearance to the surface is exactly `gap_mm`.

    The anchor gives the nearest point of the surface and the direction toward the
    specimen; the centre then sits `radius + gap` along it, so the *continuous*
    gap - from the sphere's skin, not its centre - is `gap` by construction. That
    is only true if the anchor really is the nearest point, which
    `verify_placement` goes on to check against a dense point cloud.
    """
    foot, toward_specimen = surf.anchor()
    offset = (float(radius_mm) + float(gap_mm)) * np.asarray(toward_specimen, float)
    centre = np.asarray(foot, dtype=float) + (offset if side != "remnant" else -offset)
    mask = digitise_sphere(sample.centres_mm, centre, radius_mm)
    return Marker(side=side, gap_mm=float(gap_mm), centre_mm=centre,
                  radius_mm=float(radius_mm), mask=mask,
                  indices_zyx=np.argwhere(mask))


@dataclass(frozen=True)
class Placement:
    """What checking a marker found out about it.

    `ok` means the row may be measured. When it is False the design did not fit
    - the organ is too small for that clearance, the island's wall is, the grid is
    too coarse for a marker to straddle it - and the row is reported as skipped
    instead of measured, which is the difference between a limitation of the
    specimen and a fault in the code. A fault raises.
    """

    ok: bool
    unresolved: bool
    voxels: int
    cloud_mm: float
    analytic_mm: float
    specimen_voxels: int
    remnant_voxels: int
    notes: str = ""


def verify_placement(sample: Specimen, surf: ReferenceSurface, marker: Marker,
                     cut) -> Placement:
    """Check the geometry means what its parameters say, before measuring it."""
    problems = []
    if not marker.mask.any():
        return Placement(ok=False, unresolved=True, voxels=0, cloud_mm=np.nan,
                         analytic_mm=np.nan, specimen_voxels=0, remnant_voxels=0,
                         notes="no voxel centre falls inside the marker")

    lowest = marker.indices_zyx.min(axis=0)
    highest = marker.indices_zyx.max(axis=0)
    centres = sample.centres_of(marker.mask)
    # The designed clearance is a property of the continuous sphere, so it is
    # checked from the sphere's centre against the cloud - and the voxel centres
    # are then free to be *further* away, which is the first error term.
    cloud = surf.cloud(marker.centre_mm)
    cloud_mm = float(np.linalg.norm(cloud - marker.centre_mm, axis=-1).min()) \
        - marker.radius_mm
    analytic_mm = float(surf.perpendicular_mm([marker.centre_mm])[0]) \
        - marker.radius_mm

    # -- does this marker fit the specimen at all? ----------------------------
    fits = []
    if np.any(lowest == 0) or np.any(highest == np.asarray(sample.shape) - 1):
        fits.append("the marker touches the array border, so it is truncated")
    outside_liver = int(np.count_nonzero(marker.mask & ~sample.liver))
    if outside_liver:
        fits.append(f"{outside_liver} voxel(s) of the marker sit outside the liver, "
                    f"so this organ has no room for that clearance")

    on_specimen = surf.in_specimen(centres)
    # A voxel centre that lies exactly *on* the surface is not a specimen voxel
    # and not a remnant one: which side `> 0` reports for it is round-off, not
    # geometry. Such a centre can disagree with the reference without either
    # answer being wrong, so it is counted separately and never called a fault.
    exact = surf.perpendicular_mm(centres) <= TIE_TOLERANCE_MM
    specimen_voxels = int(np.count_nonzero(on_specimen & ~exact))
    remnant_voxels = int(np.count_nonzero(~on_specimen & ~exact))
    if marker.side == "remnant" and specimen_voxels:
        fits.append(f"a remnant-side marker has {specimen_voxels} voxel(s) inside the "
                    f"specimen, so the sphere straddles the surface it faces")
    if marker.side == "specimen" and remnant_voxels:
        fits.append(f"a specimen-side marker has {remnant_voxels} voxel(s) outside the "
                    f"specimen, so the specimen is smaller than radius + clearance")
    notes = []
    if marker.side == "crossing" and min(specimen_voxels, remnant_voxels) == 0:
        fits.append("no voxel centre of the marker lands on the far side of the "
                    "surface at this spacing")
    on_face = int(np.count_nonzero(exact))
    if on_face:
        notes.append(f"{on_face} voxel centre(s) of the marker sit exactly on the "
                     f"surface, so their side is round-off rather than geometry")

    if fits:
        return Placement(ok=False, unresolved=True, voxels=int(len(centres)),
                         cloud_mm=cloud_mm, analytic_mm=analytic_mm,
                         specimen_voxels=specimen_voxels,
                         remnant_voxels=remnant_voxels,
                         notes="; ".join(fits + notes))

    # -- and does the code see what the reference sees? -----------------------
    if abs(cloud_mm - marker.gap_mm) > PLACEMENT_TOLERANCE_MM:
        problems.append(f"a dense cloud of the surface says the clearance is "
                        f"{cloud_mm:.3f} mm, not the designed {marker.gap_mm:.3f} mm")
    if abs(analytic_mm - marker.gap_mm) > PLACEMENT_TOLERANCE_MM:
        problems.append(f"the analytic reference says {analytic_mm:.3f} mm, not the "
                        f"designed {marker.gap_mm:.3f} mm")
    box = bounding_box(marker.mask)
    production = np.asarray(cut.removes(sample.ct, box))[crop_to_bbox(marker.mask,
                                                                        box)] > 0
    disputed = int(np.count_nonzero(((production > 0) != on_specimen) & ~exact))
    if disputed:
        problems.append(f"the production classification puts {disputed} marker "
                        f"voxel(s) on the other side than the reference does")

    if problems:
        raise AssertionError("; ".join([f"invalid marker placement "
                                        f"({marker.side}, gap "
                                        f"{marker.gap_mm:.2f} mm)"] + problems))
    return Placement(ok=True, unresolved=False, voxels=int(len(centres)),
                     cloud_mm=cloud_mm, analytic_mm=analytic_mm,
                     specimen_voxels=specimen_voxels,
                     remnant_voxels=remnant_voxels, notes="; ".join(notes))


# ------------------------------------------------- the distance to a voxel field
def nearest_opposite_centre_mm(queries_zyx, region, spacing_xyz) -> np.ndarray:
    """Exact |distance| from each query voxel's centre to the nearest voxel of
    the opposite class inside `region`.

    Brute force, in a window that is widened until the answer is certified: a
    voxel outside a box grown `reach` voxels per axis from the queries is at least
    `limit` millimetres from every query, so as soon as the nearest one found is
    nearer than `limit` the answer is global. Distances between centres only need
    the spacing, because a direction matrix is orthonormal and cannot change a
    length.

    `inf` when the opposite class does not exist in the window at all, which is
    the case a distance transform has no answer for either.
    """
    region = np.asarray(region) > 0
    queries = np.atleast_2d(np.asarray(queries_zyx, dtype=int))
    scale = np.asarray(spacing_xyz, dtype=float)[::-1]          # (Z, Y, X)
    answer = np.full(len(queries), np.inf)
    if not len(queries):
        return answer

    inside = region[tuple(queries.T)]
    for want_class in (True, False):
        selection = np.flatnonzero(inside == want_class)
        if not len(selection):
            continue
        mine = queries[selection]
        opposite = region != want_class
        limit = 2.0 * float(np.max(scale))
        while True:
            reach = np.ceil(limit / scale).astype(int) + 1
            low = np.maximum(mine.min(axis=0) - reach, 0)
            high = np.minimum(mine.max(axis=0) + reach + 1,
                              np.asarray(region.shape))
            window = np.argwhere(opposite[low[0]:high[0], low[1]:high[1],
                                          low[2]:high[2]])
            if window.any():
                shifted = window + low
                best = np.inf
                for index in range(len(mine)):
                    delta = (shifted - mine[index]) * scale
                    best = min(best, float(np.sqrt((delta ** 2).sum(axis=-1)).min()))
                answer[selection] = best
                # Certified: anything outside the window is further than `limit`,
                # and the nearest thing inside it is nearer than that.
                if best <= limit:
                    break
            elif (high - low).tolist() == list(region.shape):
                break                       # the whole grid, and no opposite class
            limit *= 2.0
    return answer


# ------------------------------------------------------------- one row of table
@dataclass(frozen=True)
class Measurement:
    """The four answers for one marker, and what each gap between them means."""

    geometry: str
    tilt: str
    location: str
    spacing_name: str
    frame_name: str
    side: str
    gap_mm: float
    designed_mm: float                    # L0
    centres_mm: float                     # L1
    digitised_mm: float                   # L2
    production_mm: float                  # L3
    definition_mm: float                  # L1 measured along the frame normal
    within_production: bool | None
    within_reference: bool | None
    placement: Placement
    margin_mm: float

    @property
    def usable(self) -> bool:
        return self.production_mm == self.production_mm          # not nan

    def errors(self, margin_mm: float | None = None) -> dict:
        """Each step of the waterfall, in millimetres.

        Positive means the next answer is further from the cut than the one
        before it, which is the direction that flatters a margin.
        """
        return {
            "voxelisation_mm": self.centres_mm - self.designed_mm,
            "surface_mm": self.digitised_mm - self.centres_mm,
            "transform_mm": self.production_mm - self.digitised_mm,
            "definition_mm": self.definition_mm - self.centres_mm,
            "total_mm": self.production_mm - self.designed_mm,
            "relative_percent": (100.0 * (self.production_mm - self.designed_mm)
                                 / self.designed_mm
                                 if self.designed_mm > 0 else None),
        }


GAPS_BY_SIDE = {"remnant": GAPS_MM, "specimen": SPECIMEN_GAPS_MM,
                "crossing": (CROSSING_GAP_MM,)}


def gaps_for(side: str):
    return GAPS_BY_SIDE[side]


def _unreadable(surf, sample, side, gap_mm, placement,
                margin_mm: float) -> Measurement:
    """A row for a design the grid cannot express: every level is a nan."""
    return Measurement(
        geometry=surf.kind, tilt=surf.tilt, location=surf.location,
        spacing_name=sample.spacing_name, frame_name=sample.frame_name,
        side=side, gap_mm=gap_mm, designed_mm=float(gap_mm),
        centres_mm=float("nan"), digitised_mm=float("nan"),
        production_mm=float("nan"), definition_mm=float("nan"),
        within_production=None, within_reference=None,
        placement=placement, margin_mm=float(margin_mm))


def measure(sample: Specimen, surf: ReferenceSurface, side: str, gap_mm: float,
            channel_index: int = 1, margin_mm: float = MARGIN_MM) -> Measurement:
    """One marker, measured four ways, through the real production entry point.

    The structure goes into the case as the channel it would really be, so
    `structure_margins` - not a re-implementation of it - is what produces L3.
    """
    cut = surf.cut()
    marker = place_marker(sample, surf, side, gap_mm)
    placement = verify_placement(sample, surf, marker, cut)
    if not marker.mask.any():
        # A 5 mm sphere has no voxel centre at all in a 6 mm slice, so there is
        # nothing to measure in either direction: the row stays a skip.
        return _unreadable(surf, sample, side, gap_mm, placement, margin_mm)

    masks = {"liver": with_voxel_data(sample.ct, sample.liver.astype(np.uint8))}
    for index, key in enumerate(STRUCTURE_KEYS):
        if index == channel_index:
            masks[key] = with_voxel_data(sample.ct, marker.mask.astype(np.uint8))
    maps = compute_distance_maps(sample.ct, masks, margin_mm=MAP_MARGIN_MM)

    centres = sample.centres_of(marker.mask)
    perpendicular = surf.perpendicular_mm(centres)
    entry = next((item for item in structure_margins(maps, cut, margin_mm)
                  if item["channel"] == STRUCTURE_CHANNELS[channel_index]), None)

    digitised = nearest_opposite_centre_mm(marker.indices_zyx,
                                           surf.region_mask(sample),
                                           sample.spacing_xyz)

    return Measurement(
        geometry=surf.kind,
        tilt=surf.tilt, location=surf.location,
        spacing_name=sample.spacing_name, frame_name=sample.frame_name,
        side=side, gap_mm=gap_mm,
        designed_mm=gap_mm,
        centres_mm=float(perpendicular.min()),
        digitised_mm=float(digitised.min()),
        production_mm=(float(entry["distance_mm"]) if entry else float("nan")),
        definition_mm=float(np.abs(surf.definition_mm(centres)).min()),
        within_production=(None if entry is None else entry["within_margin"]),
        within_reference=None if entry is None else bool(gap_mm < margin_mm),
        placement=placement, margin_mm=float(margin_mm))


# ------------------------------------------------------------------- the design
def configurations(spacings=SPACINGS, frames=("identity", "rz30"),
                   geometries=GEOMETRIES, tilts=("axial", "oblique")):
    """Every (specimen, surface) pair the sweep measures, without repeating work.

    One specimen per grid and one surface per (specimen, geometry, tilt, place):
    the markers are what change from row to row, so the expensive parts are built
    once each and shared by every row that uses them.
    """
    for spacing_name in spacings:
        for frame_name in frames:
            sample = specimen(spacing_name, frame_name)
            for kind in geometries:
                for tilt in tilts:
                    for location in LOCATIONS[kind]:
                        yield sample, surface(kind, sample, tilt, location)


def collect(spacings=SPACINGS, frames=("identity", "rz30"),
            geometries=GEOMETRIES, tilts=("axial", "oblique"),
            gaps_by_side=None, locations=None) -> list:
    """The whole sweep, or a named subset of it, as a list of rows.

    Skipped rows - designs the specimen cannot hold - come back too, with their
    `placement.ok` False: which clearances a given geometry can and cannot be
    tested at is itself part of what the experiment reports.

    `locations` narrows the sweep to the parts of each surface that matter most.
    A swept island classifies every voxel against a polygon, so a standing test
    that wants both resolutions of all four geometries needs that lever.
    """
    rows = []
    by_side = gaps_by_side or GAPS_BY_SIDE
    for sample, surf in configurations(spacings, frames, geometries, tilts):
        if locations is not None and surf.location not in locations:
            continue
        for side in sides_for(surf.kind, surf.location):
            for gap_mm in by_side[side]:
                rows.append(measure(sample, surf, side, float(gap_mm)))
    return rows


def design_text() -> str:
    """The experiment's own geometry, printed before any number is believed."""
    lines = [
        f"liver: {LIVER_EXTENT_MM[0]} x {LIVER_EXTENT_MM[1]} x "
        f"{LIVER_EXTENT_MM[2]} mm box at origin {ORIGIN}",
        f"grids: {', '.join(f'{name} {SPACINGS[name]}' for name in SPACINGS)}",
        f"frames: {', '.join(FRAMES)}",
        f"markers: spheres of radius {MARKER_RADIUS_MM} mm, digitised by voxel "
        f"centre",
        f"designed clearances: remnant {GAPS_MM}, specimen {SPECIMEN_GAPS_MM}, "
        f"crossing {CROSSING_GAP_MM} mm; margin asked about {MARGIN_MM} mm",
        f"distance maps computed over a {MAP_MARGIN_MM} mm neighbourhood",
        f"plane: through the liver's centre; normals axial {AXIAL_NORMAL}, "
        f"oblique {OBLIQUE_NORMAL}",
        f"bezier: {BEZIER_BULGE_MM} mm bulge over a "
        f"{2 * BEZIER_HALF_MM} x {2 * BEZIER_HALF_MM} mm patch, faced at its apex "
        f"and its steepest flank",
        f"wedge: two perpendicular faces meeting at the liver's centre, faced "
        f"mid-face {WEDGE_ANCHOR_OFFSET_MM} mm from the edge and at the edge "
        f"itself",
        f"island: {2 * ISLAND_RADIUS_MM} mm ellipse (1.4:1) swept "
        f"{ISLAND_SWEEP_MM} mm along its normal, faced at its wall and its cap",
    ]
    return "\n".join(lines)


def table_text(rows) -> str:
    """The four answers and the gaps between them, one line per measured marker."""
    header = (f"{'geometry':9s}{'place':7s}{'tilt':9s}{'grid':12s}{'frame':9s}"
              f"{'side':10s}{'designed':>9s}{'L1':>8s}{'L2':>8s}{'L3':>10s}"
              f"{'defect':>8s}{'vox':>7s}{'surf':>7s}{'trans':>8s}{'total':>8s}"
              f"{'%':>7s}  verdict")
    lines = [header, "-" * len(header)]
    for row in rows:
        e = row.errors()
        verdict = ("skipped: " + row.placement.notes) if not row.placement.ok else (
            "agree" if row.within_production == row.within_reference else
            f"PRODUCTION {row.within_production} / TRUTH "
            f"{row.within_reference}")
        lines.append(
            f"{row.geometry:9s}{row.location:7s}{row.tilt:9s}{row.spacing_name:12s}"
            f"{row.frame_name:9s}{row.side:10s}{row.designed_mm:9.2f}"
            f"{row.centres_mm:8.3f}{row.digitised_mm:8.3f}{row.production_mm:10.3f}"
            f"{_num(e['definition_mm']):8s}{_num(e['voxelisation_mm']):7s}"
            f"{_num(e['surface_mm']):7s}{_num(e['transform_mm']):8s}"
            f"{_num(e['total_mm']):8s}"
            f"{'':>7s}  {verdict}")
    return "\n".join(lines)


def _num(value) -> str:
    """A number, or a dash for the terms that do not exist for a geometry."""
    if value is None or not np.isfinite(value):
        return "-"
    return f"{value:+.3f}"


if __name__ == "__main__":
    # `PYTHONPATH=. python tests/validation_distance.py [spacing]` - the same
    # import path `pytest` sets up, printing the design and the whole table.
    import sys
    import time

    print(design_text())
    started = time.time()
    measured = collect(spacings=(sys.argv[1],) if len(sys.argv) > 1 else SPACINGS)
    print(table_text(measured))
    print(f"\n{len(measured)} rows in {time.time() - started:.1f} s; "
          f"{sum(1 for r in measured if not r.placement.ok)} skipped, "
          f"{sum(1 for r in measured if r.placement.ok and r.within_production != r.within_reference)}"
          f" verdicts that disagree with the design.")

