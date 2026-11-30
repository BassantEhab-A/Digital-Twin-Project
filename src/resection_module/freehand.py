"""Freehand resection: draw a closed contour on the liver, cut along it.

Pipeline (pure VTK / NumPy, no Qt)
----------------------------------
1. Ray casting      screen (x, y) -> ray (near -> far through the camera)
                    -> first intersection with the liver surface (vtkOBBTree).
2. Closed contour   raw hits -> closed -> resampled by arc length -> smoothed
                    -> projected back onto the surface (vtkStaticCellLocator).
                    validate_contour() checks it before any cut is made.
3. Cutting surface  method "extrude": the contour is swept along the view
                    direction it was drawn from (a generalised cylinder,
                    "cookie cutter"), optionally ending `depth_mm` below the
                    deepest contour point (flat bottom). The removed region is
                        R = { p : proj(p) inside the 2-D contour  and
                                  (p - c) . d <= bottom }
                    and its closed surface (the "tool") is a prism.
4. Split            src.resection_module.split: the tool is rasterised on the
                    CT grid and intersected with the ORIGINAL liver mask;
                    part meshes are made from those masks; closure, components,
                    volume conservation and rasterisation are validated.
5. Cutting surface  freehand_resect() also checks the cut face itself: contour
   validation       on it, manifold, its edge on the liver surface.

All coordinates are patient LPS mm. Direction d points from the camera into
the scene (vtkCamera.GetDirectionOfProjection()).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import vtk
from matplotlib.path import Path as MplPath
from vtkmodules.util import numpy_support

from src.mesh_module.validation import _count_feature_edges, _n_components
from src.resection_module.split import Report

METHOD_EXTRUDE = "extrude"


# ======================================================== 1. ray casting
def display_ray(renderer: vtk.vtkRenderer, x: float, y: float):
    """World-space ray (near point, far point) through display pixel (x, y)."""
    out = []
    for z in (0.0, 1.0):
        renderer.SetDisplayPoint(float(x), float(y), z)
        renderer.DisplayToWorld()
        w = renderer.GetWorldPoint()
        out.append(np.asarray(w[:3], float) / (w[3] if w[3] else 1.0))
    return out[0], out[1]


class SurfaceRayCaster:
    """Ray casting and closest-point queries on one (liver) surface."""

    def __init__(self, surface: vtk.vtkPolyData):
        self.surface = surface
        self._obb = vtk.vtkOBBTree()
        self._obb.SetDataSet(surface)
        self._obb.BuildLocator()
        self._locator = vtk.vtkStaticCellLocator()
        self._locator.SetDataSet(surface)
        self._locator.BuildLocator()
        self._distance = None

    def cast(self, p_near, p_far):
        """First hit of the segment near -> far with the surface, or None."""
        pts, ids = vtk.vtkPoints(), vtk.vtkIdList()
        self._obb.IntersectWithLine(tuple(p_near), tuple(p_far), pts, ids)
        if pts.GetNumberOfPoints() == 0:
            return None
        return np.asarray(pts.GetPoint(0))            # sorted from p_near

    def closest_point(self, p):
        closest = [0.0, 0.0, 0.0]
        cell_id, sub_id, dist2 = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
        self._locator.FindClosestPoint(tuple(map(float, p)), closest, cell_id, sub_id, dist2)
        return np.asarray(closest)

    def project(self, points) -> np.ndarray:
        return np.array([self.closest_point(p) for p in points]) if len(points) else np.zeros((0, 3))

    def distance(self, points) -> np.ndarray:
        """Unsigned distance of points to the surface (mm)."""
        pts = np.asarray(points, float)
        return np.linalg.norm(self.project(pts) - pts, axis=1) if len(pts) else np.zeros(0)

    def signed_distance_function(self) -> vtk.vtkImplicitPolyDataDistance:
        """Negative inside the (closed) surface."""
        if self._distance is None:
            self._distance = vtk.vtkImplicitPolyDataDistance()
            self._distance.SetInput(self.surface)
        return self._distance


# ======================================================== 2. closed contour
@dataclass
class ClosedContour:
    points: np.ndarray            # (N, 3) on the surface; closed implicitly (last -> first)
    direction: np.ndarray         # unit view direction while drawing
    raw_count: int = 0
    closure_gap_mm: float = 0.0   # end of stroke -> start, before closing
    max_gap_mm: float = 0.0       # largest jump between consecutive raw hits

    @property
    def perimeter_mm(self) -> float:
        d = np.diff(np.vstack([self.points, self.points[:1]]), axis=0)
        return float(np.linalg.norm(d, axis=1).sum())


def _resample_closed(points: np.ndarray, spacing: float) -> np.ndarray:
    loop = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(loop, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    total = s[-1]
    if total <= 0:
        return points[:1]
    n = max(int(np.ceil(total / spacing)), 3)
    t = np.linspace(0.0, total, n, endpoint=False)
    return np.column_stack([np.interp(t, s, loop[:, k]) for k in range(3)])


def _smooth_closed(points: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(points) <= window:
        return points
    k = np.ones(window) / window
    pad = window // 2
    ext = np.vstack([points[-pad:], points, points[:pad]])
    return np.column_stack([np.convolve(ext[:, i], k, mode="valid") for i in range(3)])


def build_contour(raw_points, direction, caster: SurfaceRayCaster,
                  spacing_mm: float = 1.5, smooth_window: int = 5) -> ClosedContour:
    """Raw ray-cast hits of one stroke -> closed contour on the surface."""
    raw = np.asarray(raw_points, float).reshape(-1, 3)
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    if len(raw) < 2:
        return ClosedContour(raw, d, len(raw))
    gaps = np.linalg.norm(np.diff(raw, axis=0), axis=1)
    closure = float(np.linalg.norm(raw[-1] - raw[0]))
    pts = _resample_closed(raw, spacing_mm)          # also fills gaps + closes
    pts = _smooth_closed(pts, smooth_window)
    pts = caster.project(pts)                         # back onto the surface
    return ClosedContour(pts, d, len(raw), closure, float(gaps.max(initial=0.0)))


def _plane_basis(d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    helper = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u), d


def _project_2d(points, d):
    u, v, _ = _plane_basis(d)
    p = np.asarray(points, float)
    return np.column_stack([p @ u, p @ v])


def _polygon_area(xy) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _self_intersections(xy) -> int:
    """Number of crossing pairs of non-adjacent edges of a closed 2-D polygon."""
    a = xy
    b = np.roll(xy, -1, axis=0)
    n = len(a)
    if n < 4:
        return 0
    # vectorised segment-segment test (orientation signs)
    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                       - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    A, B = a[:, None, :], b[:, None, :]
    C, D = a[None, :, :], b[None, :, :]
    cross = ((orient(A, B, C) * orient(A, B, D) < 0)
             & (orient(C, D, A) * orient(C, D, B) < 0))
    i, j = np.triu_indices(n, k=2)
    keep = ~((i == 0) & (j == n - 1))                  # first & last edge are adjacent
    return int(cross[i[keep], j[keep]].sum())


@dataclass(frozen=True)
class FreehandTolerances:
    min_points: int = 12
    min_area_mm2: float = 50.0
    max_closure_gap_mm: float = 30.0
    max_jump_mm: float = 25.0           # a bigger jump = the stroke left the liver
    on_surface_mm: float = 0.05
    boundary_on_liver_mm: float = 1.5   # cutting-surface boundary vs liver surface
    contour_on_cut_mm: float = 1e-3     # contour vs cutting (tool) surface


def validate_contour(contour: ClosedContour, caster: SurfaceRayCaster,
                     tol: FreehandTolerances | None = None) -> Report:
    tol = tol or FreehandTolerances()
    r = Report()
    n = len(contour.points)
    r.values.update(points=n, raw_points=contour.raw_count,
                    perimeter_mm=contour.perimeter_mm if n > 1 else 0.0,
                    closure_gap_mm=contour.closure_gap_mm, max_jump_mm=contour.max_gap_mm)
    r.check("enough_points", n >= tol.min_points,
            "Stroke too short - draw a loop around the region to remove.")
    if n < 3:
        return r
    r.check("closed_loop", contour.closure_gap_mm <= tol.max_closure_gap_mm,
            f"End of the stroke is {contour.closure_gap_mm:.0f} mm from its start - "
            "finish the loop near where you began.")
    r.check("stays_on_liver", contour.max_gap_mm <= tol.max_jump_mm,
            f"The stroke left the liver (jump of {contour.max_gap_mm:.0f} mm).")
    dist = caster.distance(contour.points)
    r.values["max_distance_to_surface_mm"] = float(dist.max())
    r.check("on_surface", dist.max() <= tol.on_surface_mm, "Contour is not on the liver surface.")
    xy = _project_2d(contour.points, contour.direction)
    area = _polygon_area(xy)
    crossings = _self_intersections(xy)
    r.values.update(enclosed_area_mm2=area, self_intersections=crossings)
    r.check("encloses_area", area >= tol.min_area_mm2,
            f"Loop encloses only {area:.0f} mm2 - draw a larger loop.")
    r.check("simple_loop", crossings == 0,
            f"The loop crosses itself {crossings} time(s) - draw a single, non-crossing loop.")
    return r


# ======================================================== 3. cutting surface
@dataclass
class ExtrusionCut:
    """Contour swept along d. depth_mm=None -> through the whole liver."""
    contour: ClosedContour
    depth_mm: float | None = None

    def __post_init__(self):
        self.d = self.contour.direction / np.linalg.norm(self.contour.direction)
        self.u, self.v, _ = _plane_basis(self.d)
        self.polygon = _project_2d(self.contour.points, self.d)
        if _signed_area(self.polygon) < 0:                    # CCW for capping
            self.polygon = self.polygon[::-1]
            self._pts3d = self.contour.points[::-1]
        else:
            self._pts3d = self.contour.points
        s = self.contour.points @ self.d
        self.s_contour_min, self.s_contour_max = float(s.min()), float(s.max())
        self._path = MplPath(np.vstack([self.polygon, self.polygon[:1]]), closed=True)

    @property
    def bottom(self) -> float:
        return np.inf if self.depth_mm is None else self.s_contour_max + float(self.depth_mm)

    def contains(self, points) -> np.ndarray:
        """True for points in the removed region (vectorised)."""
        p = np.asarray(points, float)
        inside = self._path.contains_points(np.column_stack([p @ self.u, p @ self.v]))
        return inside & ((p @ self.d) <= self.bottom)

    def tool_surface(self, s_near, s_far, step_mm=1.0) -> vtk.vtkPolyData:
        """Closed prism bounding the removed region between s_near and s_far.

        Walls are subdivided every `step_mm` along d so clipping them against
        the liver gives an accurate intersection line.
        """
        far = min(s_far, self.bottom)
        levels = np.linspace(s_near, far, max(int(np.ceil((far - s_near) / step_mm)), 1) + 1)
        n = len(self.polygon)
        base = self.polygon[:, 0:1] * self.u + self.polygon[:, 1:2] * self.v   # s = 0
        pts = np.vstack([base + lv * self.d for lv in levels])
        polys = vtk.vtkCellArray()
        for k in range(len(levels) - 1):
            for i in range(n):
                a, b = k * n + i, k * n + (i + 1) % n
                polys.InsertNextCell(4, (a, b, b + n, a + n))
        for k, flip in ((0, True), (len(levels) - 1, False)):             # caps
            ids = [k * n + i for i in range(n)]
            polys.InsertNextCell(n, ids[::-1] if flip else ids)
        poly = vtk.vtkPolyData()
        poly.SetPoints(_vtk_points(pts))
        poly.SetPolys(polys)
        tri = vtk.vtkTriangleFilter()
        tri.SetInputData(poly)
        tri.Update()
        return tri.GetOutput()

    def cutting_surface(self, caster: SurfaceRayCaster, liver_bounds,
                        mask_volume=None) -> vtk.vtkPolyData:
        """Part of the tool surface inside the liver = the actual cut face.

        With `mask_volume` (recommended) the tool is trimmed at the 0.5 level
        of the liver MASK, sampled at the tool vertices - the same definition
        the liver mesh is built from, and robust in concavities. Without it,
        the mesh's signed distance is used, whose inside/outside sign can be
        wrong near deep concavities of real anatomy.
        """
        s_near, s_far = _extent_along(liver_bounds, self.d)
        tool = self.tool_surface(s_near - 5.0, s_far + 5.0)
        if mask_volume is not None:
            out = clip_inside_mask(tool, mask_volume)
        else:
            clip = vtk.vtkClipPolyData()
            clip.SetInputData(tool)
            clip.SetClipFunction(caster.signed_distance_function())
            clip.InsideOutOn()                # keep distance < 0 (inside the liver)
            clip.Update()
            out = clip.GetOutput()
        clean = vtk.vtkCleanPolyData()
        clean.SetInputData(out)
        clean.Update()
        result = vtk.vtkPolyData()
        result.DeepCopy(clean.GetOutput())
        return result


def clip_inside_mask(poly, mask_volume) -> vtk.vtkPolyData:
    """Keep the part of `poly` inside a binary mask (trilinear value > 0.5).

    Works in continuous voxel-index space, so the mask's direction matrix is
    honoured; points outside the image count as outside.
    """
    from src.mesh_module.surface import index_to_world_matrix, mask_bbox
    binary = np.asarray(mask_volume.voxel_data) > 0
    z0, z1, y0, y1, x0, x1 = mask_bbox(binary)
    crop = np.pad(binary[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1], 1).astype(np.float32)
    image = vtk.vtkImageData()
    image.SetDimensions(crop.shape[2], crop.shape[1], crop.shape[0])
    image.SetOrigin(x0 - 1.0, y0 - 1.0, z0 - 1.0)
    image.SetSpacing(1.0, 1.0, 1.0)
    arr = numpy_support.numpy_to_vtk(crop.ravel(), deep=True)
    arr.SetName("inside")
    image.GetPointData().SetScalars(arr)

    to_world = index_to_world_matrix(mask_volume.spacing, mask_volume.origin, mask_volume.direction)
    poly_idx = _apply_matrix(poly, np.linalg.inv(to_world))
    probe = vtk.vtkProbeFilter()
    probe.SetInputData(poly_idx)
    probe.SetSourceData(image)
    probe.Update()
    sampled = probe.GetOutput()
    sampled.GetPointData().SetActiveScalars("inside")
    clip = vtk.vtkClipPolyData()
    clip.SetInputData(sampled)
    clip.SetValue(0.5)
    clip.InsideOutOff()                       # keep values > 0.5
    clip.Update()
    return _apply_matrix(clip.GetOutput(), to_world)


def _apply_matrix(poly, matrix4):
    m = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            m.SetElement(r, c, float(matrix4[r, c]))
    t = vtk.vtkTransform()
    t.SetMatrix(m)
    f = vtk.vtkTransformPolyDataFilter()
    f.SetInputData(poly)
    f.SetTransform(t)
    f.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(f.GetOutput())
    return out


def _signed_area(xy) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _extent_along(bounds, d):
    corners = np.array([[x, y, z] for x in bounds[0:2] for y in bounds[2:4] for z in bounds[4:6]])
    s = corners @ d
    return float(s.min()), float(s.max())


def _vtk_points(arr) -> vtk.vtkPoints:
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(arr, dtype=float), deep=True))
    return pts


def contour_polydata(points) -> vtk.vtkPolyData:
    """Closed polyline for display / export."""
    pts = np.asarray(points, float)
    poly = vtk.vtkPolyData()
    poly.SetPoints(_vtk_points(pts))
    lines = vtk.vtkCellArray()
    n = len(pts)
    lines.InsertNextCell(n + 1, list(range(n)) + [0])
    poly.SetLines(lines)
    return poly


# ======================================================== 4. cut + validation
def _boundary_points(poly) -> np.ndarray:
    fe = vtk.vtkFeatureEdges()
    fe.SetInputData(poly)
    fe.BoundaryEdgesOn()
    fe.FeatureEdgesOff()
    fe.ManifoldEdgesOff()
    fe.NonManifoldEdgesOff()
    fe.Update()
    out = fe.GetOutput()
    if out.GetNumberOfPoints() == 0:
        return np.zeros((0, 3))
    return numpy_support.vtk_to_numpy(out.GetPoints().GetData()).astype(float)


def freehand_resect(liver_surface, liver_mask_volume, cut: ExtrusionCut,
                    caster: SurfaceRayCaster, ct_volume=None, tumor_volume=None,
                    tol: FreehandTolerances | None = None):
    """Validated freehand cut.

    liver_mask_volume : the ORIGINAL liver segmentation (CT grid)
    ct_volume         : CT defining the output grid (default: the mask's grid)

    The extrusion prism (closed removal region) is rasterised onto the CT
    grid and intersected with the original mask (src.resection_module.split);
    the part meshes are made from those masks. The cutting surface itself is
    validated here. Returns (ResectionResult, cutting_surface PolyData, Report).
    """
    from src.resection_module.plane_cut import result_from_split   # avoid import cycle

    tol = tol or FreehandTolerances()
    ct_volume = ct_volume if ct_volume is not None else liver_mask_volume
    bounds = liver_surface.GetBounds()
    s_near, s_far = _extent_along(bounds, cut.d)
    tool = cut.tool_surface(s_near - 5.0, s_far + 5.0)

    result = result_from_split(
        None, liver_surface, liver_mask_volume, ct_volume, tool,
        region_test=cut.contains, tumor_volume=tumor_volume,
        extra=dict(method=METHOD_EXTRUDE,
                   extrusion_direction_lps=list(map(float, cut.d)),
                   depth_mm=None if cut.depth_mm is None else float(cut.depth_mm),
                   contour_points=int(len(cut.contour.points)),
                   contour_perimeter_mm=round(cut.contour.perimeter_mm, 1)))
    report = Report()
    report.merge(result.validation)

    # ---- the cutting surface itself -------------------------------------
    on_tool = _distance_to_surface(cut.contour.points, tool)
    report.values["contour_to_cut_surface_mm"] = float(on_tool.max())
    report.check("contour_on_cut_surface", on_tool.max() <= tol.contour_on_cut_mm,
                 "The cutting surface does not pass through the drawn contour.")
    from src.mesh_module import prepare_mask_volume
    surface_mask = prepare_mask_volume(liver_mask_volume, keep_largest=True)   # what the mesh is
    cut_surface = cut.cutting_surface(caster, bounds, surface_mask)
    has_cut = cut_surface.GetNumberOfPoints() > 0
    report.check("cut_surface_exists", has_cut, "The cutting surface does not enter the liver.")
    if has_cut:
        report.check("cut_surface_manifold",
                     _count_feature_edges(cut_surface, False, True) == 0,
                     "The cutting surface has non-manifold edges.")
        boundary = _boundary_points(cut_surface)
        bdist = caster.distance(boundary) if len(boundary) else np.zeros(1)
        report.values["cut_boundary_to_liver_mm"] = float(bdist.max())
        # The edge is on the mask's 0.5 level; the displayed liver mesh is that
        # level after smoothing, which can move it up to about one voxel.
        limit = max(tol.boundary_on_liver_mm, float(max(liver_mask_volume.spacing)))
        report.values["cut_boundary_limit_mm"] = limit
        report.values["cut_boundary_to_liver_p95_mm"] = float(np.percentile(bdist, 95))
        report.check("cut_boundary_on_liver", bdist.max() <= limit,
                     "The edge of the cutting surface is not on the liver surface.")
        report.values["cut_surface_area_mm2"] = _area(cut_surface)
        report.values["cut_surface_pieces"] = _n_components(cut_surface)
    result.validation = report
    return result, cut_surface, report


def _distance_to_surface(points, surface) -> np.ndarray:
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(surface)
    loc.BuildLocator()
    out = []
    for p in np.asarray(points, float):
        closest, dist2 = [0.0, 0.0, 0.0], vtk.reference(0.0)
        loc.FindClosestPoint(tuple(p), closest, vtk.reference(0), vtk.reference(0), dist2)
        out.append(np.sqrt(float(dist2)))
    return np.asarray(out)


def _area(poly) -> float:
    mp = vtk.vtkMassProperties()
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(poly)
    mp.SetInputConnection(tri.GetOutputPort())
    mp.Update()
    return float(mp.GetSurfaceArea())
