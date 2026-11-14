"""Stage 6 - the plan report: reproducible, readable and exportable.

The report is the only part of a planning session that leaves the application,
so it is tested as a document rather than as an object: the four things that
decide a result (case geometry, cut parameters, margin, resectogram resolution)
have to be in it, the JSON has to load back, the cut has to rebuild into the
same voxels, and the exported masks have to come home on the same grid.
"""
import json
from datetime import datetime, timezone

import numpy as np
import pytest

from src.io.nifti_io import load_nifti
from src.resection_module.cutting_plane import (
    CuttingPlane,
    liver_bounding_box,
    liver_centre_mm,
)
from src.resection_module.geometry import with_voxel_data
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_geometry import (
    BezierCut,
    MultiPlaneCut,
    SplineCut,
)
from src.resection_module.resection_report import (
    DISCLAIMER,
    PLAN_VERSION,
    build_report,
    plan_from_report,
    to_markdown,
    write_report,
)
from synthetic import box_mask, make_volume

SHAPE = (30, 30, 30)
SPACING = (1.0, 1.0, 1.0)           # cubes, so a millimetre is an index step

LIVER = (10, 24, 4, 25, 4, 25)
VESSELS = (20, 22, 10, 14, 10, 14)
TUMOR = (12, 14, 18, 22, 18, 22)
PORTAL = (18, 18, 12, 14, 4, 25)    # the cut surface runs through it
SEGMENT = (10, 24, 4, 25, 4, 14)

PLANE_Z = 18.0
MARGIN_MM = 2.0
STAMP = datetime(2026, 11, 10, 9, 30, 0, tzinfo=timezone.utc)


@pytest.fixture
def engine():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING)
    masks = {
        "liver": with_voxel_data(ct, box_mask(SHAPE, *LIVER)),
        "liver_vessels": with_voxel_data(ct, box_mask(SHAPE, *VESSELS)),
        "liver_tumor": with_voxel_data(ct, box_mask(SHAPE, *TUMOR)),
        "portal_vein_and_splenic_vein": with_voxel_data(ct, box_mask(SHAPE, *PORTAL)),
        "liver_segment_3": with_voxel_data(ct, box_mask(SHAPE, *SEGMENT)),
    }
    return ResectionEngine(ct, masks)


def plane():
    return CuttingPlane(point=(0.0, 0.0, PLANE_Z), normal=(0, 0, 1))


def reported(engine, cut=None, margin_mm=MARGIN_MM):
    """The report of one plan, at a fixed moment so two runs can be compared."""
    result = engine.plan(cut or plane(), margin_mm=margin_mm)
    return build_report(result, engine, generated_utc=STAMP)


# ------------------------------------------------------------------ what it records
def test_the_report_records_everything_that_decides_the_result(engine):
    report = reported(engine)

    assert report["plan_version"] == PLAN_VERSION
    assert report["generated_utc"] == "2026-11-10 09:30:00 UTC"
    assert report["cut"]["parameters"] == plane().parameters()
    assert report["cut"]["label"] == plane().label
    assert report["margin_mm"] == MARGIN_MM

    volume = engine.ct_volume
    assert report["case"]["shape_zyx"] == list(volume.voxel_data.shape)
    assert report["case"]["spacing_xyz"] == list(volume.spacing)
    assert report["case"]["origin_xyz"] == list(volume.origin)
    assert report["case"]["direction"] == list(volume.direction)
    assert report["case"]["structures"]["liver"] == int(
        box_mask(SHAPE, *LIVER).sum())


def test_an_unconfirmed_plan_says_so(engine):
    result = engine.plan(plane(), margin_mm=MARGIN_MM)
    assert reported(engine)["confirmed"] is False

    engine.confirm(result)
    assert build_report(result, engine, generated_utc=STAMP)["confirmed"] is True


def test_the_resectogram_reports_its_own_resolution_and_layers(engine):
    resectogram = engine.resectogram(plane(), margin_mm=MARGIN_MM)
    statistics = reported(engine)["resectogram"]

    assert (statistics["rows"], statistics["columns"]) == resectogram.shape
    assert statistics["pixel_mm"] == resectogram.pixel_mm
    assert statistics["tissue_layers"] == [
        layer.label for layer in resectogram.layers]
    assert statistics["segments"] == ["Segment III"]
    assert statistics["area_by_tissue_cm2"] == (
        resectogram.statistics()["area_by_tissue_cm2"])


def test_a_plan_without_a_resectogram_still_reports(engine):
    """A result that never got its picture must not make the report claim one."""
    result = engine.plan(plane(), margin_mm=MARGIN_MM)
    result.resectogram = None

    report = build_report(result, engine, generated_utc=STAMP)

    assert report["resectogram"] is None
    assert "no resectogram" in to_markdown(report)


# -------------------------------------------------------------------- as data
def test_the_report_is_json_and_loads_back_unchanged(engine):
    report = reported(engine)

    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)

    assert json.loads(text) == report


def test_the_same_plan_written_twice_gives_the_same_file(engine, tmp_path):
    report = reported(engine)

    write_report(tmp_path / "a", report)
    write_report(tmp_path / "b", report)

    assert (tmp_path / "a" / "plan.json").read_text("utf-8") == \
        (tmp_path / "b" / "plan.json").read_text("utf-8")


def test_the_margin_violation_travels_with_the_report(engine):
    report = reported(engine)

    assert [entry["structure"] for entry in report["structure_margins"]] == [
        "Portal veins", "Hepatic veins", "Tumour"]
    assert report["warnings"] == [
        "Portal veins is 0.5 mm from the cut surface, inside the 2.0 mm margin."]


# -------------------------------------------------------------------- as prose
def test_the_markdown_shows_the_measurements_and_the_disclaimer(engine):
    markdown = to_markdown(reported(engine))

    for expected in ("# Virtual liver resection plan",
                     "## Case geometry",
                     "## Cutting surface",
                     "## Measurements",
                     "## Structures against the cutting surface",
                     "## Resectogram",
                     "## Warnings",
                     f"- Method: **{plane().label}**",
                     DISCLAIMER,
                     "Total liver volume",
                     "Future liver remnant",
                     "| Portal veins | 0.50 mm"):
        assert expected in markdown


def test_no_row_of_the_markdown_is_left_as_a_placeholder(engine):
    markdown = to_markdown(reported(engine))

    assert "n/a" not in markdown            # every field the page promises exists
    assert "None" not in markdown


# ------------------------------------------------------------- rebuilding a plan
def cuts_for(engine):
    """One of each cutting method, placed on this case's liver."""
    centre = liver_centre_mm(engine.ct_volume, engine.liver_mask.voxel_data)
    plane_at_centre = CuttingPlane(point=centre, normal=(1, 2, 3))
    return [
        plane_at_centre,
        MultiPlaneCut((plane_at_centre, plane_at_centre.rotated((0, 0, 1), 40.0))),
        SplineCut.ellipse(centre, (0, 1, 2), radius_mm=7.0, sweep_mm=30.0),
        BezierCut(plane_at_centre, bulge_mm=9.0, half_width_mm=25.0,
                  half_height_mm=30.0),
    ]


@pytest.mark.parametrize("index", range(4))
def test_a_report_rebuilds_the_plan_it_describes(engine, index):
    cut = cuts_for(engine)[index]
    original = engine.plan(cut, margin_mm=MARGIN_MM)

    rebuilt = plan_from_report(json.loads(
        json.dumps(reported(engine, cut), sort_keys=True)))
    replayed = engine.plan(rebuilt, margin_mm=MARGIN_MM)

    assert type(rebuilt) is type(cut)
    assert rebuilt.label == cut.label
    assert np.array_equal(replayed.resected.voxel_data,
                          original.resected.voxel_data)
    assert replayed.measurements == original.measurements


def test_a_rebuilt_plan_needs_only_the_json(engine, tmp_path):
    """Nothing but the exported file: no session, no slider positions, no memory."""
    write_report(tmp_path, reported(engine))

    resected = plan_from_report(json.loads(
        (tmp_path / "plan.json").read_text("utf-8")))

    box = liver_bounding_box(engine.liver_mask.voxel_data)
    assert resected.removes(engine.ct_volume, box).any()


# -------------------------------------------------------------------- exporting
def test_write_report_emits_the_documents_and_the_masks(engine, tmp_path):
    result = engine.plan(plane(), margin_mm=MARGIN_MM)
    directory = tmp_path / "case 1" / "resection"

    written = write_report(directory, build_report(result, engine), result)

    assert [path.name for path in written] == [
        "plan.json", "plan.md", "resected.nii.gz", "remaining.nii.gz",
        "margin_band.nii.gz"]
    assert all(path.stat().st_size > 0 for path in written)
    assert directory.exists()                 # created, not assumed to be there


def test_the_exported_masks_come_back_on_the_case_grid(engine, tmp_path):
    result = engine.plan(plane(), margin_mm=MARGIN_MM)

    write_report(tmp_path, build_report(result, engine), result)

    for attribute in ("resected", "remaining", "margin_band"):
        original = getattr(result, attribute)
        loaded = load_nifti(str(tmp_path / f"{attribute}.nii.gz"))

        assert np.array_equal(loaded.voxel_data, original.voxel_data)
        assert np.allclose(loaded.spacing, original.spacing)
        assert np.allclose(loaded.origin, original.origin)
        assert np.allclose(loaded.direction, original.direction)


def test_a_cut_without_a_margin_exports_two_masks(engine, tmp_path):
    result = engine.plan(plane(), margin_mm=0.0)

    written = write_report(tmp_path, build_report(result, engine), result)

    assert [path.name for path in written] == [
        "plan.json", "plan.md", "resected.nii.gz", "remaining.nii.gz"]


def test_the_page_says_whether_the_plan_was_confirmed(engine):
    """A printout of a preview must not read like a plan somebody agreed to.

    Exporting after confirming used to write the accepted plan with the preview's
    flag, so the only copy leaving the room described a cut nobody had agreed to
    take - and said nothing about the operations that had.
    """
    assert "preview, not confirmed" in to_markdown(reported(engine))

    engine.confirm(engine.plan(plane(), margin_mm=MARGIN_MM))
    accepted = engine.accepted_state()

    page = to_markdown(build_report(accepted, engine, generated_utc=STAMP))
    assert "- Status: confirmed plan" in page
    assert f"- Method: **{accepted.cut_label}**" in page
