"""Independent reference maths for the A2 scientific validation tests.

Phase A2 validates the resection arithmetic, so the tests cannot ask the
production code what it computed and then agree with it: that only proves the
code is deterministic. Everything here is written from the textbook definitions
instead - a physical point is `origin + D . (spacing x (index + 0.5))`, a plane
is the set of points whose projection on its normal is zero, a volume is a
voxel count times the voxel volume - and is evaluated on a dense float64
coordinate field, the slow obvious way.

That difference in method is the point. Production measures an affine function
of the voxel index with three 1-D arrays in float32 (see
`src.resection_module.geometry.axis_affine`); this file builds every voxel
centre of the grid explicitly in float64. Two implementations that agree have
said something about the maths; two implementations that share a helper could
only ever agree. The only definitions restated here are the mathematical ones
the modules document - uniform Catmull-Rom, the even-odd point-in-polygon test,
the cubic Bezier bump - never a call into the code under test, so nothing in
this file imports from `src.resection_module`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# An integer voxel index names a voxel *corner*, so its centre sits half a
# voxel further along every axis. The whole +0.5 business is what this constant
# is for, and it is the single most easy thing to get wrong in this project.
VOXEL_CENTRE_OFFSET = 0.5

MM3_PER_CM3 = 1000.0

# Round-off allowance for a float32 signed distance. Production evaluates the
# distance field in float32, whose relative precision is ~1.2e-7; on the ~40 mm
# coordinates of these test grids that is under 5e-6 mm. One order of magnitude
# larger, this band, is what separates "the two implementations disagree about
# the maths" from "a voxel that lies exactly on the surface was classified by
# the last bit of round-off".
FLOAT32_TOLERANCE_MM = 1e-4


# ------------------------------------------------------------------ frames
def rotation_matrix(axis, angle_deg: float) -> np.ndarray:
    """Rodrigues rotation of `angle_deg` about a patient-space `axis`.

    Written from the axis/angle formula, not from a library, so the direction
    matrices the tests hand to the engine are ones the tests can also read.
    """
    vector = np.asarray(axis, dtype=float)
    vector = vector / np.linalg.norm(vector)
    angle = np.deg2rad(float(angle_deg))
    cross = np.array([[0.0, -vector[2], vector[1]],
                      [vector[2], 0.0, -vector[0]],
                      [-vector[1], vector[0], 0.0]])
    return (np.cos(angle) * np.eye(3)
            + np.sin(angle) * cross
            + (1.0 - np.cos(angle)) * np.outer(vector, vector))


def mirrored_matrix(*signs) -> np.ndarray:
    """A diagonal direction matrix: a frame whose axes point the other way."""
    return np.diag(np.asarray(signs, dtype=float))


def voxel_jacobian_mm3(spacing_xyz, direction) -> float:
    """The millimetre volume one voxel index step claims: |det D . diag(s)|.

    The mapping from a voxel index to a patient point is linear with matrix
    `D . diag(spacing)`, so the volume a voxel occupies is the determinant of
    that product. A rotation has determinant 1 and a mirror -1, so for any
    orthonormal direction matrix this comes back as the plain product of the
    spacings - which is the statement a volume test can actually be checked
    against: tissue does not grow because the scanner was tilted.
    """
    axes = (np.asarray(direction, dtype=float).reshape(3, 3)
            @ np.diag(np.asarray(spacing_xyz, dtype=float)))
    return float(abs(np.linalg.det(axes)))


def volume_from_equivalent_sphere_mm3(radius_mm: float) -> float:
    """The volume a sphere of `radius_mm` would have.

    ITK reports the volume of a label only as the radius of the sphere with the
    same volume, so this is how a third-party count of the same mask is read
    back in millimetres cubed.
    """
    return 4.0 / 3.0 * np.pi * float(radius_mm) ** 3


def unit(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    return array / np.linalg.norm(array)


def in_plane_axes(normal) -> tuple:
    """Two unit vectors spanning the plane through `normal`.

    The resectogram and the curved cuts read a surface in the plane's own (u, v)
    coordinates, and any orthonormal pair does: which pair is a choice, not a
    result, so the tests only assert things that are true of every choice (see
    the Bezier bump, which is zero on the patch border whichever way the patch
    is turned). This mirrors the documented construction - take the patient
    axis least parallel to the normal, and Gram-Schmidt it.
    """
    normal = unit(normal)
    helper = np.eye(3)[int(np.argmin(np.abs(normal)))]
    u = unit(helper - normal * float(np.dot(helper, normal)))
    return u, np.cross(normal, u)


# ------------------------------------------------------------------ the grid
@dataclass(frozen=True)
class Grid:
    """A physical voxel grid, described by the four numbers that define it.

    Built from the same literal tuples the tests pass to `make_volume`, never
    read back off the engine: if the engine's geometry were wrong, the
    reference would have to be wrong in the same way to agree with it.
    """

    shape_zyx: tuple
    spacing_xyz: tuple
    origin_xyz: tuple
    direction: tuple

    @property
    def matrix(self) -> np.ndarray:
        return np.asarray(self.direction, dtype=float).reshape(3, 3)

    @property
    def voxel_mm3(self) -> float:
        return float(np.prod(self.spacing_xyz))

    def indices(self) -> np.ndarray:
        """Every voxel *corner* index as float64, shaped (Z, Y, X, 3) = (i, j, k)."""
        k, j, i = np.meshgrid(*(np.arange(size, dtype=float)
                                for size in self.shape_zyx), indexing="ij")
        return np.stack([i, j, k], axis=-1)

    def centres_mm(self) -> np.ndarray:
        """Patient mm position of every voxel centre: `o + D . (s . (idx + 1/2))`.

        Dense, float64, one multiply for the whole grid - the long way round,
        which is why it is an independent check of the affine shortcut.
        """
        scaled = (self.indices() + VOXEL_CENTRE_OFFSET) * np.asarray(
            self.spacing_xyz, dtype=float)
        return np.asarray(self.origin_xyz, dtype=float) + scaled @ self.matrix.T

    def voxels(self, mask) -> int:
        return int(np.count_nonzero(np.asarray(mask) > 0))

    def volume_cm3(self, mask) -> float:
        """Voxel count times voxel volume: the definition the engine claims."""
        return self.voxels(mask) * self.voxel_mm3 / MM3_PER_CM3


# ------------------------------------------------------------------ surfaces
def plane_distance(grid: Grid, point, normal) -> np.ndarray:
    """`(x - point) . normal` at every voxel centre, in millimetres, float64."""
    return (grid.centres_mm() - np.asarray(point, dtype=float)) @ unit(normal)


def plane_removed(grid: Grid, point, normal) -> np.ndarray:
    """The half-space on the positive side of the surface - the specimen."""
    return plane_distance(grid, point, normal) > 0.0


def multi_plane_removed(grid: Grid, planes) -> np.ndarray:
    """The union of several half-spaces: a wedge is what two of them overlap to."""
    return np.logical_or.reduce([plane_removed(grid, point, normal)
                                 for point, normal in planes])


def bezier_distance(grid: Grid, point, normal, bulge_mm: float,
                    half_width_mm: float, half_height_mm: float) -> np.ndarray:
    """Signed distance to a plane pushed out by a bicubic bump.

    The bump is the separable product of two cubic Bernstein interiors: with
    t and s running 0..1 across the patch, `3t(1 - t)` is the sum of the two
    middle cubic polynomials, so it is 0 at each border and 3/4 in the middle -
    which makes the highest point of the surface exactly 9/16 of `bulge_mm`
    above the plane, at the patch centre.
    """
    normal = unit(normal)
    u_axis, v_axis = in_plane_axes(normal)
    offset = grid.centres_mm() - np.asarray(point, dtype=float)
    height = offset @ normal
    u = offset @ u_axis
    v = offset @ v_axis

    inside = (np.abs(u) <= half_width_mm) & (np.abs(v) <= half_height_mm)
    t = np.clip((u / half_width_mm + 1.0) * 0.5, 0.0, 1.0)
    s = np.clip((v / half_height_mm + 1.0) * 0.5, 0.0, 1.0)
    return height - np.where(inside, 3.0 * t * (1.0 - t) * 3.0 * s * (1.0 - s)
                             * float(bulge_mm), 0.0)


def bezier_removed(grid: Grid, point, normal, bulge_mm: float,
                   half_width_mm: float, half_height_mm: float) -> np.ndarray:
    return bezier_distance(grid, point, normal, bulge_mm,
                           half_width_mm, half_height_mm) > 0.0


# ------------------------------------------------------------------ loops
def catmull_rom_closed(points_2d, samples_per_segment: int = 8) -> np.ndarray:
    """Uniform Catmull-Rom samples of a closed 2-D polyline.

    The cubic Hermite blend of the four neighbouring control points, written
    out from the standard matrix form of the uniform Catmull-Rom basis.
    """
    points = np.asarray(points_2d, dtype=float)
    pieces = []
    for index in range(len(points)):
        p0 = points[index - 1]
        p1 = points[index]
        p2 = points[(index + 1) % len(points)]
        p3 = points[(index + 2) % len(points)]
        t = np.linspace(0.0, 1.0, int(samples_per_segment), endpoint=False)
        column = np.column_stack([np.ones_like(t), t, t ** 2, t ** 3])
        basis = 0.5 * np.array([[0.0, 2.0, 0.0, 0.0],
                                [-1.0, 0.0, 1.0, 0.0],
                                [2.0, -5.0, 4.0, -1.0],
                                [-1.0, 3.0, -3.0, 1.0]])
        control = np.array([p0, p1, p2, p3], dtype=float)
        pieces.append(column @ basis @ control)
    return np.concatenate(pieces)


def inside_polygon(u: np.ndarray, v: np.ndarray, polygon) -> np.ndarray:
    """Even-odd point-in-polygon test: count the ray crossings, keep the odds."""
    polygon = np.asarray(polygon, dtype=float)
    inside = np.zeros(np.shape(u), dtype=bool)
    for index in range(len(polygon)):
        (u0, v0) = polygon[index]
        (u1, v1) = polygon[(index + 1) % len(polygon)]
        if v0 == v1:
            continue
        straddles = (v0 > v) != (v1 > v)
        crossing_u = u0 + (u1 - u0) * (v - v0) / (v1 - v0)
        inside ^= straddles & (u < crossing_u)
    return inside


def spline_removed(grid: Grid, normal, control_points, sweep_mm: float,
                   samples_per_segment: int = 8) -> np.ndarray:
    """The island cored out by a closed loop swept along its own normal."""
    normal = unit(normal)
    u_axis, v_axis = in_plane_axes(normal)
    points = np.asarray(control_points, dtype=float)
    centre = points.mean(axis=0)

    # The loop is planar by definition: the control points are read in the
    # plane that passes through their centroid, and the smoothed curve is
    # written back in that plane's own (u, v) millimetres.
    offset = points - centre
    flat = np.stack([offset @ u_axis, offset @ v_axis], axis=1)
    loop = catmull_rom_closed(flat, samples_per_segment)

    centres = grid.centres_mm() - centre
    u = centres @ u_axis
    v = centres @ v_axis
    w = centres @ normal
    return inside_polygon(u, v, loop) & (np.abs(w) <= 0.5 * float(sweep_mm))


def spline_uv_of(grid: Grid, normal, point) -> tuple:
    """The (u, v, w) millimetre coordinates of every voxel about `point`."""
    u_axis, v_axis = in_plane_axes(unit(normal))
    offset = grid.centres_mm() - np.asarray(point, dtype=float)
    return (offset @ u_axis, offset @ v_axis, offset @ unit(normal))


# ------------------------------------------------------------------ comparison
def surface_adjacent(classification) -> np.ndarray:
    """Voxels that sit on the boundary of their own class, in six-neighbour terms.

    A voxel all of whose neighbours are classified the same way is nowhere near
    the cutting surface, and no amount of round-off can move it: only a voxel
    that already straddles the surface can be decided by the last bit of a
    float32 distance. Voxels on the edge of the crop count as adjacent, because
    the classification cannot be seen through the crop border from inside it.
    """
    classification = np.asarray(classification) > 0
    adjacent = np.zeros(classification.shape, dtype=bool)
    for axis in range(3):
        for shift in (-1, 1):
            other = np.roll(classification, shift, axis=axis)
            # Rolling wraps, so undo the wrap-around at the two faces.
            face = [slice(None)] * 3
            face[axis] = 0 if shift > 0 else -1
            other[tuple(face)] = classification[tuple(face)]
            adjacent |= classification != other
    for axis in range(3):
        for edge in (0, -1):
            here = [slice(None)] * 3
            here[axis] = edge
            adjacent[tuple(here)] = True
    return adjacent


def disagreement(liver, expected, actual, distance_mm=None) -> dict:
    """Where the reference and the engine classify a liver voxel differently.

    `distance_mm` is the reference distance to the cutting surface, and a
    disagreement is only explainable if it happens on that surface: a voxel the
    two calls sort to opposite sides while sitting millimetres away from the cut
    is an arithmetic error, not round-off. Without a distance, the six-neighbour
    boundary is used instead, which needs to know nothing but the classification.
    """
    liver = np.asarray(liver) > 0
    expected = np.asarray(expected) > 0
    actual = np.asarray(actual) > 0

    left_behind = liver & expected & ~actual
    taken_as_well = liver & actual & ~expected
    moved = left_behind | taken_as_well

    away = moved & ~surface_adjacent(expected)
    result = {
        "left_behind": int(np.count_nonzero(left_behind)),
        "taken_as_well": int(np.count_nonzero(taken_as_well)),
        "voxels": int(np.count_nonzero(moved)),
        "interior_voxels": int(np.count_nonzero(away)),
        "furthest_mm": None,
    }
    if distance_mm is not None:
        distance_mm = np.abs(np.asarray(distance_mm, dtype=float))
        result["furthest_mm"] = (float(distance_mm[moved].max())
                                 if moved.any() else 0.0)
    return result


def check_classification(liver, expected, actual, distance_mm=None,
                         tolerance_mm: float = FLOAT32_TOLERANCE_MM) -> dict:
    """Assert the reference and the engine agree, ties on the surface excepted.

    Two ways a disagreement can be honest, and both are checked rather than
    waved through: the voxel may lie within `tolerance_mm` of the surface (a
    float32 round-off tie), and it must in any case be a boundary voxel in six
    neighbour terms. Returns the disagreement, so a test can insist it was
    empty altogether.
    """
    apart = disagreement(liver, expected, actual, distance_mm)
    if not apart["voxels"]:
        return apart

    problems = [f"the reference and the engine disagree about {apart['voxels']} "
                f"liver voxel(s): {apart['left_behind']} left behind, "
                f"{apart['taken_as_well']} taken that the reference keeps"]
    if apart["interior_voxels"]:
        problems.append(
            f"{apart['interior_voxels']} of them sit away from the surface with "
            f"every neighbour on their side, which round-off cannot explain")
    if apart["furthest_mm"] is not None:
        problems.append(
            f"the widest disagreement is {apart['furthest_mm']:.3e} mm from the "
            f"surface, past the {tolerance_mm:g} mm float32 allowance"
            if apart["furthest_mm"] > tolerance_mm else
            f"all of them lie within {apart['furthest_mm']:.3e} mm of the surface, "
            f"inside the {tolerance_mm:g} mm float32 allowance")
    if apart["interior_voxels"] or (apart["furthest_mm"] is not None
                                    and apart["furthest_mm"] > tolerance_mm):
        raise AssertionError("; ".join(problems))
    return apart


