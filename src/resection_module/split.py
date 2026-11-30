"""Split the liver into removed / remnant parts, validate, and rasterise to masks.

Source of truth
---------------
The ORIGINAL liver segmentation (voxel mask on the CT grid) is never replaced
by a mesh. The cut is represented by a closed "removal region" surface (tool):

    plane     -> bounding box clipped by the plane (removed side)
    freehand  -> the extruded contour prism

and the voxel masks are

    removed = original_liver AND rasterise(tool)          (CT grid, no resampling)
    remnant = original_liver AND NOT removed

so  removed + remnant == original_liver  exactly, voxel for voxel.

Meshes
------
    plane     : vtkClipClosedSurface of the liver surface (exact, capped)
    freehand  : FlyingEdges of the two voxel masks (a robust closed-mesh
                boolean with a non-convex cutter is not available in VTK)

Validation (Report)
-------------------
    closure       each part mesh: no boundary / non-manifold edges, outward
    components    mesh components and voxel components per part, detached
                  remnant tissue
    conservation  voxels: exact partition of the original mask
                  meshes: V_removed + V_remnant == V_liver (within tolerance)
    rasterisation tool raster == exact region test, except voxels whose
                  centre is within half a voxel diagonal of the tool surface
    agreement     Dice(rasterised part mesh, part mask) per part
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk
import vtk
from vtkmodules.util import numpy_support

from src.core.medical_volume import MedicalVolume
from src.mesh_module.surface import SurfaceOptions, build_surface, index_to_world_matrix, mask_bbox
from src.mesh_module.validation import (_count_feature_edges, _points, _signed_volume_and_centroid,
                                        _triangles, compare_headers)

MESH_FROM_CLIP = "clipped liver surface (vtkClipClosedSurface)"
MESH_FROM_MASKS = "re-meshed from the voxel masks (vtkFlyingEdges3D)"


# ================================================================ report
@dataclass
class Report:
    """Named pass/fail checks + numbers + non-fatal warnings."""
    checks: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    def check(self, name, ok, message=None):
        self.checks[name] = bool(ok)
        if not ok and message:
            self.messages.append(message)

    def merge(self, other: "Report", prefix: str = "") -> None:
        for k, v in other.checks.items():
            self.checks[prefix + k] = v
        for k, v in other.values.items():
            self.values[prefix + k] = v
        self.messages += other.messages
        self.warnings += other.warnings

    def to_dict(self):
        def clean(v):
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            return v
        return dict(passed=self.passed, checks=dict(self.checks),
                    values={k: clean(v) for k, v in self.values.items()},
                    messages=list(self.messages), warnings=list(self.warnings))


@dataclass(frozen=True)
class SplitTolerances:
    mesh_conservation_clip: float = 0.002       # relative, exact clip + caps
    mesh_conservation_remesh: float = 0.02      # relative, two FlyingEdges surfaces
    min_dice: float = 0.90                      # mesh raster vs mask, parts >= dice_min_ml
    dice_min_ml: float = 1.0
    significant_component_ml: float = 0.1       # smaller = voxel aliasing fragments
    detached_warning_ml: float = 1.0


# ================================================================ geometry
def _transform(poly, matrix4) -> vtk.vtkPolyData:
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
    return f.GetOutput()


def rasterize_closed_surface(poly, reference, bbox=None) -> np.ndarray:
    """Voxels of `reference`'s grid whose CENTRE lies inside a closed surface.

    reference : MedicalVolume (only shape + geometry are used)
    bbox      : (z0, z1, y0, y1, x0, x1) inclusive index box to evaluate
                (default: the whole image). Outside it the result is False.
    The surface is moved into continuous index space first, so oblique and
    flipped direction matrices are handled exactly.
    """
    shape = reference.voxel_data.shape
    out = np.zeros(shape, bool)
    if poly is None or poly.GetNumberOfPoints() == 0:
        return out
    if bbox is None:
        bbox = (0, shape[0] - 1, 0, shape[1] - 1, 0, shape[2] - 1)
    z0, z1, y0, y1, x0, x1 = (int(v) for v in bbox)

    to_index = np.linalg.inv(index_to_world_matrix(reference.spacing, reference.origin,
                                                   reference.direction))
    poly_idx = _transform(poly, to_index)

    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(poly_idx)
    stencil.SetOutputSpacing(1.0, 1.0, 1.0)
    stencil.SetOutputOrigin(0.0, 0.0, 0.0)
    stencil.SetOutputWholeExtent(x0, x1, y0, y1, z0, z1)
    stencil.SetTolerance(0.0)
    to_image = vtk.vtkImageStencilToImage()
    to_image.SetInputConnection(stencil.GetOutputPort())
    to_image.SetInsideValue(1)
    to_image.SetOutsideValue(0)
    to_image.SetOutputScalarTypeToUnsignedChar()
    to_image.Update()
    arr = numpy_support.vtk_to_numpy(to_image.GetOutput().GetPointData().GetScalars())
    out[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1] = arr.reshape(z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1) > 0
    return out


def box_surface(bounds) -> vtk.vtkPolyData:
    """Closed, triangulated, point-merged box."""
    x0, x1, y0, y1, z0, z1 = bounds
    pts = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    cells = vtk.vtkCellArray()
    for a, b, c, d in quads:
        cells.InsertNextCell(3, (a, b, c))
        cells.InsertNextCell(3, (a, c, d))
    poly = vtk.vtkPolyData()
    p = vtk.vtkPoints()
    p.SetData(numpy_support.numpy_to_vtk(pts, deep=True))
    poly.SetPoints(p)
    poly.SetPolys(cells)
    return poly


def plane_tool(plane, liver_bounds, margin_mm=20.0) -> vtk.vtkPolyData:
    """Closed removal region of a plane cut: box around the liver, removed side."""
    from src.resection_module.plane_cut import clip_closed_surface
    b = np.asarray(liver_bounds, float) + np.array([-1, 1, -1, 1, -1, 1]) * margin_mm
    return clip_closed_surface(box_surface(b), plane)


# ================================================================ measurements
def mesh_components(poly):
    """[(n_triangles, volume_ml), ...] per connected piece, largest first."""
    if poly is None or poly.GetNumberOfCells() == 0:
        return []
    conn = vtk.vtkPolyDataConnectivityFilter()
    conn.SetInputData(poly)
    conn.SetExtractionModeToAllRegions()
    conn.ColorRegionsOn()
    conn.Update()
    out = conn.GetOutput()
    pts, tris = _points(out), _triangles(out)
    arr = out.GetCellData().GetArray("RegionId")
    if arr is not None:
        region = numpy_support.vtk_to_numpy(arr)
    else:                                    # VTK labels points: take each triangle's first point
        region = numpy_support.vtk_to_numpy(out.GetPointData().GetArray("RegionId"))[tris[:, 0]]
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    comps = [(int((region == r).sum()), float(vol[region == r].sum()) / 1000.0)
             for r in np.unique(region)]
    return sorted(comps, key=lambda t: -abs(t[1]))


def voxel_components(binary: np.ndarray, voxel_ml: float):
    """Volumes (mL) of face-connected pieces, largest first."""
    if not binary.any():
        return []
    labels = sitk.ConnectedComponent(sitk.GetImageFromArray(binary.astype(np.uint8)), False)
    sizes = np.bincount(sitk.GetArrayViewFromImage(labels).ravel())[1:]
    return sorted((float(s) * voxel_ml for s in sizes), reverse=True)


def mesh_is_closed(poly) -> bool:
    return (poly.GetNumberOfCells() > 0
            and _count_feature_edges(poly, True, False) == 0
            and _count_feature_edges(poly, False, True) == 0)


def mesh_volume_ml(poly) -> float:
    if poly is None or poly.GetNumberOfCells() == 0:
        return 0.0
    v, _ = _signed_volume_and_centroid(_points(poly), _triangles(poly))
    return v / 1000.0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * float((a & b).sum()) / float(s)


def _crop_box(binary, pad, shape):
    z0, z1, y0, y1, x0, x1 = mask_bbox(binary)
    return (max(z0 - pad, 0), min(z1 + pad, shape[0] - 1),
            max(y0 - pad, 0), min(y1 + pad, shape[1] - 1),
            max(x0 - pad, 0), min(x1 + pad, shape[2] - 1))


# ================================================================ main entry
def split_and_validate(liver_surface, liver_mask, ct_volume, tool,
                       removed_mesh=None, remnant_mesh=None, region_test=None,
                       tumor_volume=None, tol: SplitTolerances | None = None,
                       region_mask=None):
    """Rasterise the removal region onto the ORIGINAL liver mask, split, validate.

    liver_surface : closed liver mesh the cut was made on (for conservation)
    liver_mask    : ORIGINAL liver segmentation (MedicalVolume, CT grid)
    ct_volume     : the CT (defines the output grid; must match liver_mask)
    tool          : closed surface of the removal region, or None with
    region_mask   : the removal region already as a CT-grid boolean array (brush)
    removed_mesh, remnant_mesh : part meshes if already made (plane clip);
                    None -> re-meshed from the voxel masks
    region_test   : exact membership function points -> bool (cross-check)
    Returns (removed MedicalVolume, remnant MedicalVolume, meshes dict, Report, volumes dict)
    """
    tol = tol or SplitTolerances()
    report = Report()

    # ---- 0. the original segmentation must already be on the CT grid -----
    mismatch = compare_headers(liver_mask, ct_volume, _HeaderTol())
    if mismatch:
        raise ValueError("The liver mask is not on the CT grid (" + "; ".join(mismatch) +
                         "). Refusing to resample the original segmentation.")
    liver = np.asarray(liver_mask.voxel_data) > 0
    if not liver.any():
        raise ValueError("The liver mask is empty.")
    shape = liver.shape
    d = np.asarray(ct_volume.direction, float).reshape(3, 3)
    voxel_ml = abs(np.linalg.det(d)) * float(np.prod(ct_volume.spacing)) / 1000.0
    box = _crop_box(liver, 2, shape)
    sl = np.s_[box[0]:box[1] + 1, box[2]:box[3] + 1, box[4]:box[5] + 1]

    # ---- 1. voxel masks by rasterising the removal region -----------------
    if tool is not None:
        tool_raster = rasterize_closed_surface(tool, ct_volume, box)
    else:
        tool_raster = np.asarray(region_mask, bool)
        if tool_raster.shape != shape:
            raise ValueError("Region mask is not on the CT grid.")
    removed = liver & tool_raster
    remnant = liver & ~removed
    report.values.update(liver_voxels=int(liver.sum()), removed_voxels=int(removed.sum()),
                         remnant_voxels=int(remnant.sum()), voxel_ml=voxel_ml)
    report.check("masks_partition_original_exactly",
                 int(removed.sum()) + int(remnant.sum()) == int(liver.sum())
                 and not (removed & remnant).any()
                 and not (removed & ~liver).any() and not (remnant & ~liver).any(),
                 "Removed + remnant masks do not partition the original liver mask.")
    report.check("removes_tissue", removed.any(), "The cut removes no liver tissue.")
    report.check("keeps_tissue", remnant.any(), "The cut removes the whole liver.")
    if tool is not None:
        report.check("tool_closed", mesh_is_closed(tool), "The removal region surface is not closed.")

    if region_test is not None:
        zyx = np.argwhere(liver)
        affine = index_to_world_matrix(ct_volume.spacing, ct_volume.origin, ct_volume.direction)
        world = zyx[:, ::-1].astype(float) @ affine[:3, :3].T + affine[:3, 3]
        exact = np.asarray(region_test(world), bool)
        raster = tool_raster[tuple(zyx.T)]
        differ = np.flatnonzero(exact != raster)
        report.values["raster_vs_exact_differing_voxels"] = int(len(differ))
        half_diag = 0.5 * float(np.linalg.norm(ct_volume.spacing))
        worst = 0.0
        if len(differ) and tool is None:
            worst = float("inf")                # voxel region: must agree exactly
        elif len(differ):
            dist = vtk.vtkImplicitPolyDataDistance()
            dist.SetInput(tool)
            worst = max(abs(dist.EvaluateFunction(*world[i])) for i in differ)
        report.values["raster_vs_exact_worst_distance_mm"] = worst
        report.check("rasterization_matches_cut", worst <= half_diag + 1e-6,
                     "Rasterised removal region disagrees with the cut away from its surface.")

    # ---- 2. meshes ----------------------------------------------------------
    geo = (ct_volume.spacing, ct_volume.origin, ct_volume.direction)
    if removed_mesh is None or remnant_mesh is None:
        source = MESH_FROM_MASKS
        removed_mesh = build_surface(removed, *geo, options=SurfaceOptions())
        remnant_mesh = build_surface(remnant, *geo, options=SurfaceOptions())
    else:
        source = MESH_FROM_CLIP
    report.values["mesh_source"] = source

    parts = {"removed": (removed_mesh, removed), "remnant": (remnant_mesh, remnant)}
    mesh_ml = {}
    for name, (mesh, mask) in parts.items():
        if mesh.GetNumberOfCells() == 0:
            report.check(f"{name}_mesh_closed", not mask.any(), f"The {name} mesh is empty.")
            mesh_ml[name] = 0.0
            continue
        report.check(f"{name}_mesh_closed", mesh_is_closed(mesh),
                     f"The {name} mesh is not closed.")
        mesh_ml[name] = mesh_volume_ml(mesh)
        report.check(f"{name}_mesh_outward", mesh_ml[name] > 0,
                     f"The {name} mesh normals point inward.")

        # components: mesh and voxels
        m_comps = mesh_components(mesh)
        v_comps = voxel_components(mask[sl], voxel_ml)
        sig = tol.significant_component_ml
        report.values[f"{name}_mesh_components"] = len(m_comps)
        report.values[f"{name}_mesh_components_significant"] = sum(
            abs(v) >= sig for _, v in m_comps)
        report.values[f"{name}_mesh_component_ml"] = [round(v, 2) for _, v in m_comps[:10]]
        report.values[f"{name}_voxel_components"] = len(v_comps)
        report.values[f"{name}_voxel_components_significant"] = sum(v >= sig for v in v_comps)
        report.values[f"{name}_voxel_component_ml"] = [round(v, 2) for v in v_comps[:10]]
        report.values[f"{name}_aliasing_fragments_ml"] = round(sum(v for v in v_comps if v < sig), 3)

        # mesh vs mask agreement
        mask_ml = float(mask.sum()) * voxel_ml
        raster = rasterize_closed_surface(mesh, ct_volume, box)
        dsc = dice(raster[sl], mask[sl])
        report.values[f"{name}_mesh_vs_mask_dice"] = round(dsc, 4)
        report.values[f"{name}_mesh_vs_mask_volume_rel"] = (
            round((mesh_ml[name] - mask_ml) / mask_ml, 4) if mask_ml else 0.0)
        if mask_ml >= tol.dice_min_ml:
            report.check(f"{name}_mesh_matches_mask", dsc >= tol.min_dice,
                         f"The {name} mesh does not match its voxel mask (Dice {dsc:.3f}).")

        report.check(f"{name}_components_consistent",
                     report.values[f"{name}_mesh_components_significant"]
                     <= report.values[f"{name}_voxel_components_significant"],
                     f"The {name} mesh has more significant pieces than its voxel mask.")

    # detached remnant tissue (no blood supply once cut off)
    v_rem = report.values.get("remnant_voxel_component_ml", [])
    detached = sum(v for v in v_rem[1:] if v >= tol.significant_component_ml)
    report.values["detached_remnant_ml"] = round(detached, 2)
    if detached >= tol.detached_warning_ml:
        report.warnings.append(f"{detached:.1f} mL of remnant is cut off from the main remnant "
                               "and would lose its blood supply.")

    # ---- 3. volume conservation ------------------------------------------
    liver_mesh_ml = mesh_volume_ml(liver_surface)
    parts_ml = mesh_ml["removed"] + mesh_ml["remnant"]
    rel = (parts_ml - liver_mesh_ml) / liver_mesh_ml if liver_mesh_ml else 0.0
    limit = tol.mesh_conservation_clip if source == MESH_FROM_CLIP else tol.mesh_conservation_remesh
    report.values.update(liver_mesh_ml=liver_mesh_ml, parts_mesh_ml=parts_ml,
                         mesh_conservation_rel=rel, mesh_conservation_limit=limit)
    report.check("mesh_volume_conserved", abs(rel) <= limit,
                 f"Removed + remnant mesh volume differs from the liver by {100 * rel:+.2f} %.")
    largest_ml = voxel_components(liver[sl], voxel_ml)
    outside = sum(largest_ml[1:]) if largest_ml else 0.0
    report.values["segmentation_outside_largest_component_ml"] = round(outside, 2)

    # ---- 4. functional volumes from the masks -------------------------------
    functional = liver.copy()
    tumor_ml = 0.0
    if tumor_volume is not None and tumor_volume.voxel_data.shape == shape:
        tumor = np.asarray(tumor_volume.voxel_data) > 0
        tumor_ml = float((liver & tumor).sum()) * voxel_ml
        functional &= ~tumor
    volumes = dict(
        total_ml=float(functional.sum()) * voxel_ml,
        removed_ml=float((functional & removed).sum()) * voxel_ml,
        retained_ml=float((functional & remnant).sum()) * voxel_ml,
        tumor_ml=tumor_ml, tumor_excluded=tumor_ml > 0,
        removed_mesh_ml=mesh_ml["removed"], remnant_mesh_ml=mesh_ml["remnant"],
    )

    removed_vol = MedicalVolume(removed.astype(np.uint8), *geo)
    remnant_vol = MedicalVolume(remnant.astype(np.uint8), *geo)
    meshes = {"removed": removed_mesh, "remnant": remnant_mesh}
    return removed_vol, remnant_vol, meshes, report, volumes


@dataclass(frozen=True)
class _HeaderTol:
    header_mm: float = 1e-3
    header_direction: float = 1e-4


# ================================================================ saving
def save_mask_like_reference(mask_volume, path, reference_path=None):
    """Write a CT-grid mask; if a reference file is given, in ITS orientation.

    Only an axis permutation / flip (sitk.DICOMOrient) is applied - no
    interpolation - and the written header must equal the reference header.
    """
    img = sitk.GetImageFromArray(np.asarray(mask_volume.voxel_data, np.uint8))
    img.SetSpacing(tuple(map(float, mask_volume.spacing)))
    img.SetOrigin(tuple(map(float, mask_volume.origin)))
    img.SetDirection(tuple(map(float, mask_volume.direction)))
    if reference_path is not None:
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(reference_path))
        reader.ReadImageInformation()
        code = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(reader.GetDirection())
        img = sitk.DICOMOrient(img, code)
        problems = []
        if tuple(img.GetSize()) != tuple(reader.GetSize()):
            problems.append(f"size {img.GetSize()} != {reader.GetSize()}")
        for name, a, b, t in (("spacing", img.GetSpacing(), reader.GetSpacing(), 1e-3),
                              ("origin", img.GetOrigin(), reader.GetOrigin(), 1e-3),
                              ("direction", img.GetDirection(), reader.GetDirection(), 1e-4)):
            if np.max(np.abs(np.subtract(a, b))) > t:
                problems.append(f"{name} differs")
        if problems:
            raise ValueError(f"Cannot write {path} on the reference grid: " + "; ".join(problems))
    sitk.WriteImage(img, str(path), useCompression=True)


def verify_saved_masks(removed_path, remnant_path, liver_path) -> Report:
    """Re-read the written masks and the ORIGINAL liver file, compare voxel for voxel."""
    report = Report()
    imgs = {k: sitk.ReadImage(str(p)) for k, p in
            (("removed", removed_path), ("remnant", remnant_path), ("liver", liver_path))}
    ref = imgs["liver"]
    same_grid = all(
        img.GetSize() == ref.GetSize()
        and np.allclose(img.GetSpacing(), ref.GetSpacing(), atol=1e-3)
        and np.allclose(img.GetOrigin(), ref.GetOrigin(), atol=1e-3)
        and np.allclose(img.GetDirection(), ref.GetDirection(), atol=1e-4)
        for img in (imgs["removed"], imgs["remnant"]))
    report.check("saved_on_original_grid", same_grid,
                 "Saved masks are not on the grid of the original liver segmentation.")
    if same_grid:
        a = {k: sitk.GetArrayViewFromImage(v) > 0 for k, v in imgs.items()}
        report.check("saved_masks_partition_original",
                     not (a["removed"] & a["remnant"]).any()
                     and np.array_equal(a["removed"] | a["remnant"], a["liver"]),
                     "Saved removed + remnant do not reproduce the original liver mask exactly.")
        report.values["saved_removed_voxels"] = int(a["removed"].sum())
    return report
