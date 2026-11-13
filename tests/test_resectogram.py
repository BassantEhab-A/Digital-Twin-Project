"""Stage 6 - the resectogram: the cutting surface as a 2D picture.

The picture is only trustworthy if three things hold, and each is tested against
hand-placed boxes: the pixel positions come back to the patient frame the cut was
made in, the tissue labels come from the same masks the volumetry used, and the
distances are the ones the Stage 2 maps measured.
"""
import numpy as np
import pytest

from src.resection_module.cutting_plane import AXIS_NORMALS, CuttingPlane
from src.resection_module.geometry import with_voxel_data
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_geometry import (
    BezierCut,
    MultiPlaneCut,
    SplineCut,
)
from src.resection_module.resectogram import (
    CODE_NOTHING,
    DEFAULT_PIXEL_MM,
    build_resectogram,
)
from synthetic import box_mask, make_volume, rotated_direction

SHAPE = (30, 30, 30)                    # (Z, Y, X)
SPACING = (1.0, 1.5, 1.0)               # (X, Y, Z)

LIVER = (10, 24, 4, 25, 4, 25)          # 15 mm tall, 22 x 22 mm wide
VESSELS = (20, 22, 10, 14, 10, 14)      # 2 mm above the cut
TUMOR = (12, 14, 18, 22, 18, 22)        # 4 mm below it, off to one side
PORTAL = (18, 18, 12, 14, 4, 25)        # the cut surface runs right through it
SEGMENT = (10, 24, 4, 25, 4, 14)        # the left half of the liver, in x

PLANE_Z = 18.0


def case(spacing=SPACING, origin=(0.0, -4.0, 6.0), direction=None):
    """An engine over a liver with a vein above, a tumour below and a segment."""
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=spacing,
                     origin=origin,
                     direction=rotated_direction(20, "z") if direction is None
                     else direction)
    masks = {
        "liver": with_voxel_data(ct, box_mask(SHAPE, *LIVER)),
        "liver_vessels": with_voxel_data(ct, box_mask(SHAPE, *VESSELS)),
        "liver_tumor": with_voxel_data(ct, box_mask(SHAPE, *TUMOR)),
        "portal_vein_and_splenic_vein": with_voxel_data(ct, box_mask(SHAPE, *PORTAL)),
        "liver_segment_3": with_voxel_data(ct, box_mask(SHAPE, *SEGMENT)),
    }
    return ResectionEngine(ct, masks)


@pytest.fixture
def engine():
    return case()


def plane(z=PLANE_Z, normal=(0, 0, 1)):
    return CuttingPlane(point=(0.0, 0.0, z), normal=normal)


def isotropic_engine():
    """The same anatomy on a 1 mm cubic grid, so a distance has one right answer."""
    return case(spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0),
                direction=(1, 0, 0, 0, 1, 0, 0, 0, 1))


def tissue_labels(resectogram):
    return set(resectogram.statistics()["area_by_tissue_cm2"])


# ------------------------------------------------------- where the pixels are
def test_the_surface_pixels_lie_on_the_cutting_surface(engine):
    """The frame, the direction matrix and the origin all have to agree.

    A flat plane is the case with an exact answer: every pixel of its
    resectogram sits on the plane, to well within a rounding step.
    """
    resectogram = engine.resectogram(plane())

    points = resectogram.points_mm()[resectogram.on_liver]
    offset = (points - np.asarray(plane().point)) @ np.asarray(plane().normal)
    assert resectogram.on_liver.any()
    assert np.abs(offset).max() < 1e-3


def test_the_pixel_grid_is_measured_in_millimetres_from_the_patient_origin(engine):
    """Consecutive columns step by exactly one pixel along the frame's u axis."""
    resectogram = engine.resectogram(plane())

    step = resectogram.points_mm()[0, 1] - resectogram.points_mm()[0, 0]
    axes = np.array([resectogram.u_axis, resectogram.v_axis, resectogram.normal])

    assert np.allclose(step, resectogram.pixel_mm * np.asarray(resectogram.u_axis))
    assert np.allclose(axes @ axes.T, np.eye(3))      # an orthonormal frame


def test_an_island_is_crossed_only_inside_its_loop(engine):
    """Outside the swept spline there is no cut face, so there is no pixel."""
    centre = engine.liver_centre_mm
    island = SplineCut.ellipse(centre, (0, 0, 1), radius_mm=6.0, sweep_mm=20.0)
    flat = CuttingPlane(point=centre, normal=(0, 0, 1))

    resectogram = engine.resectogram(island)

    assert resectogram.crossed.sum() < engine.resectogram(flat).crossed.sum()
    in_plane = resectogram.points_mm()[resectogram.crossed][:, :2] - centre[:2]
    assert np.linalg.norm(in_plane, axis=1).max() <= 6.0 + resectogram.pixel_mm


def test_a_curved_surface_is_sampled_where_it_actually_bends(engine):
    """Against the flat surface it came from, the patch lifts the middle only."""
    base = CuttingPlane(point=engine.liver_centre_mm, normal=AXIS_NORMALS["axial"])
    bulge = 10.0

    flat = engine.resectogram(base)
    curved = engine.resectogram(BezierCut(base, bulge_mm=bulge))

    both = curved.on_liver & flat.on_liver
    lift = (curved.height_mm - flat.height_mm)[both]
    # s(0.5) * s(0.5) * bulge for the separable bicubic bump, s(t) = 3t(1 - t).
    assert lift.max() == pytest.approx(0.75 * 0.75 * bulge, abs=curved.pixel_mm)
    assert lift.min() >= -1e-4            # a positive bulge never digs below the plane


def test_a_wedge_is_read_from_the_plane_it_was_hinged_on(engine):
    flat = plane(normal=AXIS_NORMALS["axial"])
    wedge = MultiPlaneCut((flat, flat.rotated((1, 0, 0), 45)))

    resectogram = engine.resectogram(wedge)

    assert resectogram.cut_label == wedge.label
    assert np.allclose(np.asarray(resectogram.normal), np.asarray(flat.normal))
    assert resectogram.on_liver.any()


def test_pixel_size_is_the_caller_trade_off(engine):
    """Half the resolution, roughly a quarter of the samples, same area."""
    fine = engine.resectogram(plane(), pixel_mm=1.5)
    coarse = engine.resectogram(plane(), pixel_mm=6.0)

    assert coarse.shape[0] < fine.shape[0] and coarse.shape[1] < fine.shape[1]
    assert coarse.statistics()["projected_surface_cm2"] == pytest.approx(
        fine.statistics()["projected_surface_cm2"], rel=0.25)


# ------------------------------------------------------------ what it touches
# The anatomy is hand-placed in voxel indices, so the labelling and distance
# tests run on the 1 mm cubic case: there, index and millimetre say the same
# thing and an expectation can be exact.
def test_the_picture_names_the_tissue_the_surface_runs_through():
    resectogram = isotropic_engine().resectogram(plane())

    assert tissue_labels(resectogram) == {
        "Parenchyma (liver)", "Portal veins"}      # only the portal vein is cut
    assert "Tumour" not in tissue_labels(resectogram)


def test_the_lesion_wins_the_pixel_the_vein_is_pushing_on():
    """Layers are painted weakest first, so a tumour is never hidden by a vein."""
    engine = isotropic_engine()
    masks = dict(engine.masks)
    both = box_mask(SHAPE, 18, 18, 10, 14, 10, 14)     # one slab, two structures
    masks["liver_tumor"] = with_voxel_data(engine.ct_volume, both)
    masks["liver_vessels"] = with_voxel_data(engine.ct_volume, both)

    resectogram = ResectionEngine(engine.ct_volume, masks).resectogram(plane())

    codes = {layer.label: code for code, layer in enumerate(resectogram.layers)}
    assert (resectogram.tissue == codes["Tumour"]).any()
    assert not (resectogram.tissue == codes["Hepatic veins"]).any()


def test_a_structure_clear_of_the_cut_shows_its_distance():
    engine = isotropic_engine()
    masks = {key: mask for key, mask in engine.masks.items()
             if key != "portal_vein_and_splenic_vein"}     # nothing transected

    distances = ResectionEngine(engine.ct_volume, masks).resectogram(plane()).distance_mm

    # The veins' nearest voxel centre sits 2.5 mm past a cut at 18.0, and the
    # surface is sampled at the centre before it, where the map says 2.0 mm.
    assert np.nanmin(distances) == pytest.approx(2.0, abs=1e-4)
    assert np.nanmax(distances) > 10.0              # corners, far from everything


def test_tissue_the_surface_enters_is_measured_at_zero():
    resectogram = isotropic_engine().resectogram(plane())

    transected = resectogram.tissue > 1        # anything past the parenchyma layer
    assert transected.any()
    assert np.all(resectogram.distance_mm[transected] == pytest.approx(0.0))


def test_surface_outside_the_liver_mask_is_counted_separately():
    """An oblique case projects a rectangle wider than the liver it came from."""
    resectogram = case().resectogram(plane())

    assert resectogram.outside_liver.any()
    assert not resectogram.on_liver[resectogram.outside_liver].any()
    assert resectogram.statistics()["outside_liver_cm2"] > 0.0


def test_only_crossed_pixels_describe_tissue(engine):
    """An uncrossed column is background, not a sample of whatever is at it."""
    centre = engine.liver_centre_mm
    island = SplineCut.ellipse(centre, (0, 0, 1), radius_mm=4.0, sweep_mm=15.0)

    resectogram = engine.resectogram(island)

    assert np.all(resectogram.tissue[~resectogram.crossed] == CODE_NOTHING)
    assert np.all(np.isnan(resectogram.distance_mm[~resectogram.crossed]))


# ------------------------------------------------------------------- the margin
def test_the_margin_highlights_the_pixels_inside_it(engine):
    distances = engine.resectogram(plane(), margin_mm=5.0)
    wide = engine.resectogram(plane(), margin_mm=12.0)

    assert distances.violated_mask().sum() < wide.violated_mask().sum()
    expected = (distances.distance_mm < 5.0) & distances.on_liver
    assert np.array_equal(distances.violated_mask(), expected)
    assert wide.statistics()["at_risk_cm2"] > distances.statistics()["at_risk_cm2"]


def test_without_a_margin_nothing_is_claimed_to_be_at_risk(engine):
    resectogram = engine.resectogram(plane(), margin_mm=0.0)

    assert not resectogram.violated_mask().any()
    assert resectogram.statistics()["at_risk_cm2"] == 0.0
    assert np.isfinite(resectogram.distance_mm[resectogram.on_liver]).any()


# ------------------------------------------------------------------- segments
def test_the_segment_layer_comes_from_the_case_masks():
    engine = isotropic_engine()

    resectogram = engine.resectogram(plane())

    segment = resectogram.segment_labels.index("Segment III")
    labelled = (resectogram.segment == segment) & resectogram.on_liver
    unlabelled = resectogram.on_liver & ~labelled
    statistics = resectogram.statistics()

    # SEGMENT is the left half of the liver in x, so the labels have to be the
    # left of the picture, over about half of it.
    assert labelled.any() and unlabelled.any()
    assert not ((resectogram.segment > 0) & ~resectogram.on_liver).any()
    assert resectogram.points_mm()[labelled][..., 0].max() < 16.0
    assert resectogram.points_mm()[unlabelled][..., 0].min() > 13.0
    assert statistics["area_by_segment_cm2"]["Segment III"] == pytest.approx(
        statistics["projected_surface_cm2"] / 2, rel=0.2)


def test_a_case_without_segments_draws_no_segment_layer(engine):
    masks = {key: mask for key, mask in engine.masks.items() if "segment" not in key}
    bare = ResectionEngine(engine.ct_volume, masks)

    resectogram = bare.resectogram(plane())

    assert resectogram.segment_labels == ("",)
    assert not resectogram.segment.any()


# ------------------------------------------------------------- how it is built
def test_the_resectogram_reads_the_maps_the_margin_band_used(engine):
    """One set of distance maps per case: the two measurements cannot disagree."""
    before = engine.distance_maps(margin_mm=20.0)

    engine.resectogram(plane(), margin_mm=2.0)

    assert engine.distance_maps(margin_mm=20.0) is before


def test_points_off_the_grid_have_no_distance(engine):
    maps = engine.distance_maps()
    inside = np.asarray(engine.liver_centre_mm, dtype=float)[None, :]
    far = inside + np.array([0.0, 0.0, 1e4])

    near = maps.distances_at_points("parenchyma", np.vstack([inside, far]))

    assert np.isfinite(near[0]) and near[0] < 0.0       # the liver centre is inside
    assert np.isnan(near[1])


def test_an_empty_surface_is_still_a_picture(engine):
    """A cut that misses the organ has no pixels to label, and says so."""
    misses = plane(z=300.0)

    resectogram = engine.resectogram(misses)

    assert not resectogram.on_liver.any()
    assert resectogram.statistics()["projected_surface_cm2"] == 0.0
    assert resectogram.statistics()["nearest_structure_mm"] is None


def test_the_module_needs_no_engine(engine):
    """build_resectogram is the whole job; the engine is a convenience wrapper."""
    cut = plane()

    resectogram = build_resectogram(cut, engine.ct_volume, engine.masks,
                                    engine.distance_maps(), margin_mm=3.0,
                                    pixel_mm=DEFAULT_PIXEL_MM)

    assert resectogram.margin_mm == 3.0
    assert resectogram.statistics()["projected_surface_cm2"] > 0.0
