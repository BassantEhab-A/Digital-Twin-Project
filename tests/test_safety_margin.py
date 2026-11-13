"""Stage 5 - the configurable safety margin.

The margin answers "how close does this cut come to that structure?" with the
signed distance maps of Stage 2 and the surface distance any `Cut` can provide,
so the numbers are checked against hand-placed boxes at known millimetre
offsets: an exact expectation is possible, and an axis-order mistake shows up.
"""
import numpy as np
import pytest

from src.resection_module.cutting_plane import CuttingPlane, liver_centre_mm
from src.resection_module.distance_maps import (
    CHANNEL_HEPATIC_VEINS,
    CHANNEL_PORTAL_VEINS,
    CHANNEL_TUMOR,
)
from src.resection_module.geometry import with_voxel_data
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_geometry import SplineCut
from src.resection_module.safety_margin import (
    margin_violation_warnings,
    structure_margins,
)
from synthetic import box_mask, make_volume

SHAPE = (30, 30, 30)                    # (Z, Y, X)
SPACING = (1.0, 1.5, 1.0)               # (X, Y, Z)

LIVER = (10, 24, 5, 25, 5, 25)
TUMOR = (15, 17, 10, 14, 10, 14)        # nearest face at voxel z = 17
VESSELS = (20, 22, 10, 14, 10, 14)      # nearest face at voxel z = 20
PORTAL = (18, 18, 12, 14, 12, 14)       # the cut surface runs through it

PLANE_Z = 18.5                          # patient mm, normal (0, 0, 1)


def case():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING)
    masks = {
        "liver": with_voxel_data(ct, box_mask(SHAPE, *LIVER)),
        "liver_tumor": with_voxel_data(ct, box_mask(SHAPE, *TUMOR)),
        "liver_vessels": with_voxel_data(ct, box_mask(SHAPE, *VESSELS)),
        "portal_vein_and_splenic_vein": with_voxel_data(ct, box_mask(SHAPE, *PORTAL)),
    }
    return ct, masks


@pytest.fixture
def engine():
    return ResectionEngine(*case())


def plane(offset_z=PLANE_Z):
    return CuttingPlane(point=(0.0, 0.0, offset_z), normal=(0, 0, 1))


def distance(z_index):
    """Signed mm distance of a voxel centre from the test plane."""
    return (z_index + 0.5) - PLANE_Z


# ------------------------------------------------------------------ the report
def test_each_structure_is_measured_from_the_cutting_surface(engine):
    report = structure_margins(engine.distance_maps(margin_mm=5.0), plane(), 1.5)

    assert [entry["channel"] for entry in report] == [
        CHANNEL_PORTAL_VEINS, CHANNEL_TUMOR, CHANNEL_HEPATIC_VEINS]
    # The tumour sits on the remnant side, the vessels on the specimen side:
    # both are measured as an unsigned distance to the surface.
    assert [entry["distance_mm"] for entry in report] == pytest.approx(
        [abs(distance(18)), abs(distance(17)), abs(distance(20))])


def test_the_organ_being_cut_is_never_reported(engine):
    report = structure_margins(engine.distance_maps(), plane(), 5.0)

    assert "parenchyma" not in {entry["channel"] for entry in report}
    assert {entry["structure"] for entry in report} == {
        "Tumour", "Hepatic veins", "Portal veins"}


def test_a_structure_outside_the_maps_neighbourhood_is_skipped():
    ct, masks = case()
    masks["portal_vein_and_splenic_vein"] = with_voxel_data(
        ct, box_mask(SHAPE, 0, 1, 0, 1, 0, 1))
    other_engine = ResectionEngine(ct, masks)

    maps = other_engine.distance_maps(margin_mm=2.0)
    report = structure_margins(maps, plane(), 5.0)

    assert CHANNEL_PORTAL_VEINS not in maps.channels
    assert [entry["channel"] for entry in report] == [CHANNEL_TUMOR,
                                                      CHANNEL_HEPATIC_VEINS]


def test_the_resolution_is_the_grid_the_distance_was_taken_on(engine):
    maps = engine.distance_maps()

    report = structure_margins(maps, plane(), 5.0)

    assert {entry["resolution_mm"] for entry in report} == {
        float(min(maps.geometry.spacing))}


def test_within_margin_marks_what_the_margin_does_not_cover(engine):
    report = structure_margins(engine.distance_maps(), plane(), 1.5)

    assert [entry["within_margin"] for entry in report] == [True, True, False]


def test_only_an_empty_report_warns_nothing(engine):
    report = structure_margins(engine.distance_maps(), plane(), 1.5)

    warnings = margin_violation_warnings(report)

    assert len(warnings) == 2
    assert warnings[0].startswith("Portal veins is 0.0 mm")
    assert warnings[1].startswith("Tumour is 1.0 mm")
    assert "inside the 1.5 mm margin" in warnings[0]
    assert margin_violation_warnings([]) == []


# ------------------------------------------------------------------ the engine
def test_the_engine_only_measures_a_margin_when_it_is_asked_for(engine):
    plain = engine.plan(plane())
    measured = engine.plan(plane(), margin_mm=1.5)

    assert plain.margin_band is None
    assert plain.structure_margins == []
    assert "safety_margin_mm" not in plain.measurements

    assert measured.measurements["safety_margin_mm"] == 1.5
    assert measured.margin_band_voxels > 0
    assert len(measured.structure_margins) == 3


def test_the_margin_band_is_the_rim_of_liver_around_the_surface(engine):
    liver = engine.liver_mask.voxel_data > 0
    band = engine.plan(plane(), margin_mm=1.5).margin_band.voxel_data > 0

    # |k - 18| <= 1.5 keeps whole slices 17, 18 and 19 of the liver.
    expected = liver.copy()
    expected[:17] = False
    expected[20:] = False
    assert np.array_equal(band, expected)
    rim_slices = 3
    liver_cross_section = (LIVER[3] - LIVER[2] + 1) * (LIVER[5] - LIVER[4] + 1)
    assert band.sum() == rim_slices * liver_cross_section


def test_a_wider_margin_only_adds_tissue(engine):
    liver = engine.liver_mask.voxel_data > 0
    narrow = engine.plan(plane(), margin_mm=1.5).margin_band.voxel_data > 0
    wide = engine.plan(plane(), margin_mm=3.5).margin_band.voxel_data > 0

    assert (narrow & ~wide).sum() == 0
    assert wide.sum() > narrow.sum()
    assert (wide & ~liver).sum() == 0


def test_the_band_of_a_cut_that_misses_the_liver_is_empty(engine):
    liver = engine.liver_mask.voxel_data > 0
    result = engine.plan(plane(offset_z=200.0), margin_mm=5.0)

    assert result.margin_band_voxels == 0
    assert result.resected_voxels == 0
    assert result.remaining_voxels == liver.sum()


def test_the_engine_warns_about_the_structures_inside_the_margin(engine):
    result = engine.plan(plane(), margin_mm=1.5)

    assert len([w for w in result.warnings if "inside the 1 mm margin" in w]) == 2
    assert engine.plan(plane(), margin_mm=0.5).warnings == []


def test_the_engine_warns_about_the_structures_inside_the_margin(engine):
    narrow = engine.plan(plane(), margin_mm=1.5).warnings
    wide = engine.plan(plane(), margin_mm=2.5).warnings

    assert len([w for w in narrow if "inside the 1.5 mm margin" in w]) == 2
    assert len([w for w in wide if "inside the 2.5 mm margin" in w]) == 3


def test_an_island_cut_bands_its_own_walls(engine):
    centre = liver_centre_mm(engine.ct_volume, engine.liver_mask.voxel_data)
    island = SplineCut.ellipse(centre, (0, 0, 1), radius_mm=6.0, sweep_mm=6.0)

    band = engine.plan(island, margin_mm=1.0).margin_band.voxel_data > 0

    liver = engine.liver_mask.voxel_data > 0
    assert band.any()
    assert (band & ~liver).sum() == 0

    # The island is 12 mm across and 6 mm deep, so its middle is more than
    # 2 mm from any wall: a margin band is a rim, not a filled core.
    k, j, i = np.ogrid[0:SHAPE[0], 0:SHAPE[1], 0:SHAPE[2]]
    across = ((i + 0.5 - centre[0]) * SPACING[0]) ** 2 \
             + ((j + 0.5 - centre[1]) * SPACING[1]) ** 2
    along = np.abs((k + 0.5 - centre[2]) * SPACING[2])
    assert (band & liver & (across < 4.0) & (along < 1.0)).sum() == 0


def test_a_small_margin_reuses_the_case_distance_maps(engine):
    engine.plan(plane(), margin_mm=5.0)
    maps = engine.distance_maps()

    engine.plan(plane(offset_z=20.0), margin_mm=8.0)

    assert engine.distance_maps() is maps
