"""Tests for freehand resection: ray casting, closed contour, cutting surface."""
import numpy as np
import pytest
import vtk

from src.mesh_module import SurfaceOptions, build_surface_from_volume, prepare_mask_volume
from src.resection_module.freehand import (ExtrusionCut, FreehandTolerances, SurfaceRayCaster,
                                           build_contour, display_ray,
                                           freehand_resect, validate_contour)
from tests.test_mesh import GEOMETRIES, _liver_phantom, _volume


@pytest.fixture(scope="module")
def scene():
    vol = prepare_mask_volume(_volume(_liver_phantom(), GEOMETRIES["oblique_25deg"]), True)
    surface = build_surface_from_volume(vol, SurfaceOptions())
    caster = SurfaceRayCaster(surface)
    window = vtk.vtkRenderWindow()          # never rendered: only camera maths
    window.SetOffScreenRendering(1)
    window.SetSize(600, 600)
    renderer = vtk.vtkRenderer()
    window.AddRenderer(renderer)
    c = np.array(surface.GetCenter())
    cam = renderer.GetActiveCamera()
    cam.SetFocalPoint(*c)
    cam.SetPosition(*(c + [0, -400, 0]))    # looking from anterior
    cam.SetViewUp(0, 0, 1)
    renderer.ResetCameraClippingRange(surface.GetBounds())
    renderer._window = window               # keep the window alive (it sizes the renderer)
    return vol, surface, caster, renderer


def _stroke(renderer, caster, xs, ys):
    hits = [caster.cast(*display_ray(renderer, x, y)) for x, y in zip(xs, ys)]
    return [h for h in hits if h is not None]


def _circle(r=60, n=120, cx=300, cy=300):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return cx + r * np.cos(t), cy + r * np.sin(t)


def test_ray_cast_hits_front_surface(scene):
    _, surface, caster, renderer = scene
    near, far = display_ray(renderer, 300, 300)
    hit = caster.cast(near, far)
    assert hit is not None
    assert caster.distance([hit])[0] < 1e-4                         # float precision
    # first hit = the anterior (camera-facing, smaller Y) side
    assert hit[1] < surface.GetCenter()[1]
    assert caster.cast(*display_ray(renderer, 2, 2)) is None        # misses


def test_contour_is_closed_simple_and_on_surface(scene):
    _, _, caster, renderer = scene
    contour = build_contour(_stroke(renderer, caster, *_circle()),
                            renderer.GetActiveCamera().GetDirectionOfProjection(), caster)
    report = validate_contour(contour, caster)
    assert report.passed, report.messages
    assert report.values["max_distance_to_surface_mm"] < 1e-6
    assert report.values["self_intersections"] == 0


@pytest.mark.parametrize("xs_ys, failing", [
    (_circle(r=3), "encloses_area"),
    ((300 + 80 * np.sin(np.linspace(0, 2 * np.pi, 160)),
      300 + 50 * np.sin(2 * np.linspace(0, 2 * np.pi, 160))), "simple_loop"),   # figure 8
    ((np.linspace(250, 350, 60), np.full(60, 300.0)), "closed_loop"),           # open line
])
def test_bad_contours_rejected(scene, xs_ys, failing):
    _, _, caster, renderer = scene
    contour = build_contour(_stroke(renderer, caster, *xs_ys),
                            renderer.GetActiveCamera().GetDirectionOfProjection(), caster)
    report = validate_contour(contour, caster)
    assert not report.passed and not report.checks[failing]


@pytest.mark.parametrize("depth", [None, 12.0])
def test_cut_is_validated(scene, depth):
    vol, surface, caster, renderer = scene
    contour = build_contour(_stroke(renderer, caster, *_circle()),
                            renderer.GetActiveCamera().GetDirectionOfProjection(), caster)
    result, cut_surface, report = freehand_resect(surface, vol, ExtrusionCut(contour, depth), caster)
    assert report.passed, report.messages
    assert result.retained_closed and result.removed_closed
    assert result.retained_ml + result.removed_ml == pytest.approx(result.total_ml)
    assert result.retained_mesh_ml + result.removed_mesh_ml == pytest.approx(result.total_ml, rel=0.01)
    assert report.values["contour_to_cut_surface_mm"] < 1e-6
    assert report.values["cut_boundary_to_liver_mm"] < FreehandTolerances().boundary_on_liver_mm
    assert report.values["remnant_mesh_components_significant"] == 1
    assert report.values["removed_mesh_components_significant"] == 1
    # masks come from the ORIGINAL segmentation and partition it exactly
    assert report.checks["masks_partition_original_exactly"]
    assert report.checks["rasterization_matches_cut"]
    assert (result.removed_mask.voxel_data | result.remnant_mask.voxel_data).sum() == \
        (vol.voxel_data > 0).sum()


def test_depth_limits_removed_volume(scene):
    vol, surface, caster, renderer = scene
    contour = build_contour(_stroke(renderer, caster, *_circle()),
                            renderer.GetActiveCamera().GetDirectionOfProjection(), caster)
    volumes = [freehand_resect(surface, vol, ExtrusionCut(contour, d), caster)[0].removed_ml
               for d in (5.0, 15.0, None)]
    assert 0 < volumes[0] < volumes[1] < volumes[2]


def test_region_membership_matches_extrusion(scene):
    _, _, caster, renderer = scene
    d = np.asarray(renderer.GetActiveCamera().GetDirectionOfProjection())
    contour = build_contour(_stroke(renderer, caster, *_circle()), d, caster)
    cut = ExtrusionCut(contour, None)
    centroid = contour.points.mean(axis=0)
    assert cut.contains([centroid + 30 * d, centroid - 30 * d]).all()     # along the view ray
    side = np.cross(d, [0, 0, 1.0])
    assert not cut.contains([centroid + 200 * side]).any()
