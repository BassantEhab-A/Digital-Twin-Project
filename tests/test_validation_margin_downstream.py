"""A2 Step 4: what the distance errors do to the figures a plan reports.

`tests/validation_downstream.py` measures each downstream output against a case
whose truth is known - a marker put at a verified clearance from a surface
written without the production code - and this file keeps the parts of that
measurement that should stay true, plus one strict `xfail` per output that is
currently wrong for a reason that can be named.

The xfail markers are the finding, not an escape: each says which decision a
surgeon would get wrong, and `strict=True` makes the run fail the moment the
behaviour is fixed, so the list cannot outlive the bug.

The cases here are the ones a standing check can afford: `iso-1.0` where a
clearance has to be expressible at all, and the swept geometries only at their
oblique tilt, which is where a region cut is least able to hide its quantisation.
The full matrix is 15 minutes of work and belongs to the investigation.
"""
import math

import pytest

import validation_downstream as ds

CLEAR, INSIDE = 5.0, 2.0
# (geometry, grid, tilt, clearance) - one clear case and one inside the margin
# per geometry. The bezier's inside case sits at 1 mm because at 2 mm it is the
# subject of `test_a_margin_the_grid_cannot_resolve_loses_its_warning`.
CASES = [("plane", "oblique", "iso-1.0", CLEAR),
         ("plane", "oblique", "iso-1.0", INSIDE),
         ("wedge", "oblique", "iso-1.0", CLEAR),
         ("wedge", "oblique", "iso-1.0", INSIDE),
         ("island", "oblique", "iso-1.0", CLEAR),
         ("island", "oblique", "iso-1.0", INSIDE),
         ("bezier", "oblique", "iso-2.0", CLEAR),
         ("bezier", "oblique", "iso-2.0", 1.0)]
ROWS = {case: ds.margin_case(*case) for case in CASES}
TRANSECTION = ds.transection_case("plane", "oblique")
OFF_MAP = ds.off_map_case("oblique")
NO_OP = ds.no_op_case("oblique")


def label(case):
    return f"{case[0]}-{case[2]}-{case[1]}-{case[3]:g}mm"


def find(rows, output):
    """The one finding this file wants, by the name the audit prints."""
    found = [row for row in rows if row.output == output]
    assert len(found) == 1, f"{output}: {len(found)} rows"
    return found[0]


def cases(**wanted):
    return [case for case in CASES
            if all(case[("geometry", "tilt", "grid", "gap").index(name)] == value
                   for name, value in wanted.items())]


# ------------------------------------------------------------------ the margin
@pytest.mark.parametrize("case", CASES, ids=[label(case) for case in CASES])
def test_the_reported_distance_never_says_a_structure_is_further_from_the_surface(case):
    """The one direction a planning number may not go, on the side that stays.

    A clearance read as larger than it is can be called safe when it is not, and
    that was the whole subject of the distance sweep: 350 of its 350 remnant-side
    rows erred this way and none the other. Every case here still respects the
    sign - the companion test to this one bounds how far *above* the truth the
    figure reaches, which is where the actual damage is.
    """
    entry = find(ROWS[case], "structure_margins.distance_mm")
    assert entry.production >= entry.reference


@pytest.mark.parametrize("case", CASES, ids=[label(case) for case in CASES])
def test_the_reported_margin_is_within_a_voxel_of_the_truth(case):
    """How much the sign above is allowed to cost. The bound is the grid's.

    A plane measures its own surface exactly, so all of a plane's error is the
    structure's own half voxel. A wedge and an island measure a transform of the
    *digitised* face instead, so theirs is that plus the face's quantisation -
    two voxels, and the reason the region cuts are the ones with a bound to
    loosen first.
    """
    geometry, spacing_name = case[0], case[2]
    entry = find(ROWS[case], "structure_margins.distance_mm")
    voxel = max(ds.SPACINGS[spacing_name])
    assert abs(entry.error) <= (voxel if geometry == "plane" else 2.0 * voxel)


@pytest.mark.parametrize("case", cases(gap=INSIDE),
                         ids=[label(c) for c in cases(gap=INSIDE)])
def test_a_structure_inside_the_margin_is_written_into_the_warnings(case):
    """The sentence, not only the number: the plan has to say it out loud.

    `margin_violation_warnings` is derived from `structure_margins`, so a margin
    read past the threshold costs the user the note as well as the figure. This
    checks the alarm goes off when it is owed; the next checks it stays quiet
    when it is not, because a warning that always fires is the same failure.
    """
    assert find(ROWS[case], "margin_violation_warnings").agreed


@pytest.mark.parametrize("case", cases(gap=CLEAR),
                         ids=[label(c) for c in cases(gap=CLEAR)])
def test_a_clear_structure_raises_no_warning(case):
    assert find(ROWS[case], "margin_violation_warnings").production == 0.0


@pytest.mark.parametrize("case", cases(geometry="plane") + cases(geometry="bezier"),
                         ids=[label(c) for c in cases(geometry="plane")
                              + cases(geometry="bezier")])
def test_the_band_volume_is_the_liver_within_the_margin(case):
    """`margin_band_cm3` agrees with counting the voxels the sentence describes.

    This is the one downstream figure that does not inherit the distance's bias,
    because it never asks for a distance to a structure: the band thresholds the
    cut's own field, so what it can get wrong is which voxels are inside the
    margin - a boundary effect the tolerance states rather than hides. The region
    cuts get their own test, because they do not agree.
    """
    assert find(ROWS[case], "margin_band_cm3").agreed


@pytest.mark.xfail(strict=True, reason=
    "A wedge's band is its two half-spaces unioned, so it keeps the corner where "
    "they overlap and reports 10.92 cm3 of liver at risk where 8.90 cm3 is. "
    "23 per cent, at every clearance, on the finest grid - the band is the sum of "
    "two cuts' bands, not the band of the surface.")
def test_the_wedges_band_is_the_liver_within_its_own_surface():
    for case in cases(geometry="wedge"):
        assert find(ROWS[case], "margin_band_cm3").agreed


# ---------------------------------------------------------------- resectogram
@pytest.mark.parametrize("case", cases(geometry="plane") + cases(geometry="bezier"),
                         ids=[label(c) for c in cases(geometry="plane")
                              + cases(geometry="bezier")])
def test_the_resectogram_draws_the_surface_it_was_given(case):
    """The pixels of the picture sit on the cutting surface, to a voxel.

    No distance is involved in this one: it is the lattice's own accuracy, the
    worst true distance of any drawn point. It matters because every other
    resectogram figure is read at those points, so a picture of the wrong surface
    puts right numbers in the wrong places.
    """
    assert find(ROWS[case], "resectogram.surface_position_mm").agreed


@pytest.mark.xfail(strict=True, reason=
    "Interpolating the zero of a Maurer field does not land on the surface: every "
    "drawn pixel of a wedge or a swept island sits 1.5 mm - a full voxel and a "
    "half, at 1 mm spacing - off the face the user asked to see.")
def test_a_region_cuts_picture_is_on_its_own_face():
    for case in cases(geometry="wedge") + cases(geometry="island"):
        assert find(ROWS[case], "resectogram.surface_position_mm").agreed


@pytest.mark.parametrize("case", CASES, ids=[label(case) for case in CASES])
def test_the_picture_reads_its_distances_at_the_nearest_voxel(case):
    """A pixel's distance is the map sampled at the nearest voxel of that map.

    The limit is therefore the diagonal of one voxel, and the point of the test is
    that the headline figure - the nearest any point of the cut face comes to a
    structure - holds inside it, at both grids and on all four geometries. What
    does not hold is where that nearest point is: see
    `test_the_nearest_structure_figure_finds_the_nearest_point`.
    """
    assert find(ROWS[case], "resectogram.nearest_structure_mm").agreed


# ------------------------------------------------------------- named defects
@pytest.mark.xfail(strict=True, reason=
    "A structure beyond the neighbourhood the distance maps are built over is "
    "skipped as an empty channel, so a cutting plane that runs straight through it "
    "reports no distance at all and raises no warning. 12.5 mm is enough to "
    "disappear; the reference is the same plane evaluated at the marker: 0 mm, "
    "inside the margin, a warning owed.")
def test_a_structure_outside_the_map_crop_is_still_reported():
    assert find(OFF_MAP, "structure_margins.distance_mm").agreed


@pytest.mark.xfail(strict=True, reason=
    "The signed Maurer field of the removed region is 0 across a whole one-voxel "
    "shell around the digitised cut face, so a region cut reports a structure as "
    "transected - 0 mm, inside any margin - when it sits a millimetre or two from "
    "the face. Measured on 100 of the sweep's 642 rows, and indistinguishable from "
    "a genuine transection in the figure the report prints.")
def test_a_structure_near_the_face_is_not_reported_as_being_in_it():
    rows = ds.margin_case("wedge", "oblique", "iso-2.0", 2.0, side="specimen")
    assert find(rows, "structure_margins.distance_mm").production > 0.0


@pytest.mark.xfail(strict=True, reason=
    "A cut that removes nothing leaves the region transform with no foreground at "
    "all, and SimpleITK's sentinel - 1.845e19 mm, a finite float that survives "
    "every check on its way to the report - is what `structure_margins` then "
    "prints as the distance from every structure to the cut.")
def test_a_cut_outside_the_liver_reports_no_distance():
    distance = find(NO_OP, "structure_margins.distance_mm")
    assert distance.agreed and distance.production < 1e3


@pytest.mark.xfail(strict=True, reason=
    "The resectogram walks each column along the frame normal and keeps the first "
    "crossing, so a swept island is unrolled at its near cap: every drawn pixel "
    "sits 3.7-4.5 mm inside the wall the picture is meant to show, and the "
    "vessels the wall runs through are not on it.")
def test_the_islands_picture_is_of_its_wall():
    for case in cases(geometry="island"):
        assert find(ROWS[case], "resectogram.is_on_the_wall_mm").agreed


@pytest.mark.xfail(strict=True, reason=
    "The distance painted on a pixel is the distance to the structure's wall, so "
    "the middle of a transected vessel reads its own radius and escapes the margin "
    "test: of the 1.92 cm2 of face the picture labels as running through the "
    "structure, 1.52 cm2 is also called at risk.")
def test_the_whole_transected_disc_is_called_at_risk():
    assert find(TRANSECTION, "resectogram.at_risk inside transected").agreed


@pytest.mark.xfail(strict=True, reason=
    "`nearest_structure_mm` is the least over the pixels the lattice happened to "
    "sample, and the picture is 2 mm while the lesion is 5 mm: 6.00 mm printed for "
    "a cut face that passes 2.22 mm from the vessel. Nothing on the figure says "
    "the search was coarser than the structure it searched for.")
def test_the_nearest_structure_figure_finds_the_nearest_point():
    rows = ds.margin_case("plane", "axial", "iso-2.0", 2.0)
    assert find(rows, "resectogram.nearest_structure_mm").agreed


@pytest.mark.xfail(strict=True, reason=
    "On a 2 mm grid a 2 mm clearance is read as 3.38 mm, which is past a 3 mm "
    "margin, so the plan reports the vessel as clear and writes no warning at all. "
    "The figure is only quantised to a voxel, and the threshold is nearer the "
    "truth than the grid can tell.")
def test_a_margin_the_grid_cannot_resolve_loses_its_warning():
    rows = ds.margin_case("bezier", "oblique", "iso-2.0", 2.0)
    assert find(rows, "margin_violation_warnings").agreed


# -------------------------------------------------------------------- evidence
def test_every_case_this_file_ran_reached_the_engine():
    """No silent empty results: each case has a row for each output.

    `margin_case` returns nothing at all for a marker that does not fit the
    organ, which would read here as a clean run. The row count is what says the
    comparisons were made, and the units are what says they are the same ones the
    audit's own table prints.
    """
    assert len(CASES) == 8
    for case in CASES:
        assert len(ROWS[case]) in (9, 10), label(case)      # 10 for an island
        assert {row.unit for row in ROWS[case]} <= {"mm", "cm2", "cm3", "count"}
    assert len(TRANSECTION) == 10 and len(OFF_MAP) == 11 and len(NO_OP) == 10
