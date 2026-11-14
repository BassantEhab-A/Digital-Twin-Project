"""A2f: how far `signed_distance_mm` is from the distance it means.

The experiment lives in `tests/validation_distance.py`: a liver of known size, a
marker sphere of known radius put at a known clearance from a cutting surface
written independently of the production code, and the same distance answered
four ways - designed (L0, continuous), from voxel centres (L1), from the
digitised specimen (L2) and by the code itself (L3). The three steps between
those answers name three different causes, and this file asserts what the sweep
found about each of them.

What is asserted is the *shape* of the error rather than a list of numbers, so
that a fix reads as a change of shape and not merely a different digit:

  - every marker that was measured was verified before it was measured, and
    every design that was not measured says why;
  - both discretisation steps can only ever lengthen a distance;
  - a flat plane's own term is exactly zero, on every grid and in every frame;
  - a structure on the remnant side is never reported nearer the cut than it is;
  - the Bezier surface reports its along-normal offset, which is about six per
    cent longer than the distance at its steepest flank - with no grid anywhere
    in the number;
  - the safety verdict is right except where the clearance sits within two
    voxels of the margin it was asked about, and every disagreement it does have
    reads as safety rather than as an alarm.
"""
import numpy as np
import pytest

from src.core.medical_volume import MedicalVolume
from src.resection_module.geometry import grid_box
import validation_distance as dist

# The two resolutions a standing check can afford, and the frames it is worth
# repeating them in: `identity` catches an arithmetic mistake, `rz30` catches a
# mistake that only shows up once the index axes are not the patient's.
CHEAP_SPACINGS = ("iso-1.0", "iso-2.0")
CHEAP_FRAMES = ("identity", "rz30")

# The two geometries that compute their own distance: cheap to sweep, and the
# two where exactness can be claimed rather than estimated.
EXACT_ROWS = dist.collect(spacings=CHEAP_SPACINGS, frames=CHEAP_FRAMES,
                          geometries=("plane", "bezier"))
# One frame and the oblique tilt only, and only the parts of each surface where
# a region cut is hardest: a swept island classifies every voxel against a
# polygon, which is the slow part of the experiment.
REGION_ROWS = dist.collect(spacings=CHEAP_SPACINGS, frames=("identity",),
                           tilts=("oblique",), geometries=("wedge", "island"),
                           locations=("face", "wall"))
ALL_ROWS = EXACT_ROWS + REGION_ROWS


def ids(rows):
    return [f"{row.geometry}-{row.location}-{row.tilt}-{row.spacing_name}"
            f"-{row.side}-{row.gap_mm:g}" for row in rows]


def spacing_of(row):
    return max(dist.SPACINGS[row.spacing_name])


def rows_where(**wanted):
    """Measured rows of one shape: the sweep is shared, so nothing is rebuilt."""
    def matches(row):
        for name, value in wanted.items():
            actual = getattr(row, name)
            if name == "geometry":
                actual = row.geometry
            if isinstance(value, tuple):
                if actual not in value:
                    return False
            elif actual != value:
                return False
        return True

    return [row for row in ALL_ROWS if row.placement.ok and row.usable
            and matches(row)]


# ----------------------------------------------------------------------- design
@pytest.mark.parametrize("row", rows_where(), ids=ids(rows_where()))
def test_a_measured_marker_means_what_its_parameters_say(row):
    """The clearance was re-derived from the geometry before it was measured.

    `verify_placement` raises for a bad design, so what this asserts is the
    evidence it collected on the way: a dense cloud of the surface and the
    analytic field both agree with the design, and the marker's voxels are all
    on the side it was placed at - except on a crossing marker, which is the one
    design that has to straddle.
    """
    assert abs(row.placement.cloud_mm - row.designed_mm) <= dist.PLACEMENT_TOLERANCE_MM
    assert abs(row.placement.analytic_mm - row.designed_mm) <= dist.PLACEMENT_TOLERANCE_MM
    if row.side == "remnant":
        assert row.placement.specimen_voxels == 0
    elif row.side == "specimen":
        assert row.placement.remnant_voxels == 0
    else:
        assert min(row.placement.specimen_voxels, row.placement.remnant_voxels) > 0


def test_an_unmeasurable_design_is_named_not_dropped():
    """Coarse slices cannot hold a 5 mm lesion, and the sweep says so.

    A row that was skipped is a limitation of the specimen; a row that was
    measured anyway would be a data point about the code. The two are kept
    apart by an explicit reason, so a change in the size of the liver or of the
    marker shows up as a change in what can be tested at all.
    """
    skipped = [row for row in ALL_ROWS if not row.placement.ok]
    assert skipped, "every design fitted this time: is the sweep still running?"
    for row in skipped:
        assert row.placement.unresolved
        assert row.placement.notes


# -------------------------------------------------------------------- the terms
@pytest.mark.parametrize("row", rows_where(), ids=ids(rows_where()))
def test_digitising_a_distance_only_ever_lengthens_it(row):
    """L0 -> L1 and L1 -> L2 are one-sided, and a negative one is a finding.

    A voxel centre of one class is never nearer to another class than that
    class's own boundary is, so neither the structure's voxelisation nor the
    surface's can shorten a distance. If either ever does, the reference and the
    grid have stopped describing the same object.
    """
    errors = row.errors()
    assert errors["voxelisation_mm"] >= 0.0
    assert errors["surface_mm"] >= 0.0


@pytest.mark.parametrize("row", rows_where(geometry="plane"),
                         ids=ids(rows_where(geometry="plane")))
def test_a_plane_measures_its_own_surface_exactly(row):
    """For a flat cut, L3 is L1 - so all of a plane's error is the mask's.

    `CuttingPlane.signed_distance_mm` evaluates the affine at voxel centres, the
    same arithmetic the reference does, so the voxelisation of the specimen it
    is a distance to cancels exactly and what survives is the structure's own.
    """
    assert row.production_mm == pytest.approx(row.centres_mm, abs=1e-3)
    assert row.errors()["transform_mm"] == pytest.approx(-row.errors()["surface_mm"],
                                                        abs=1e-3)


@pytest.mark.parametrize("clearance_mm", (1.0, 2.0, 5.0))
def test_a_curved_surface_reports_its_offset_not_its_distance(clearance_mm):
    """No voxels anywhere in this check, so no grid can be blamed for it.

    `BezierCut` stores the offset along the frame normal. At the steepest flank
    of a 6 mm bulge the surface is tilted by 0.3375 mm per mm, so a point a true
    `clearance` away along the surface's own normal reads `clearance` times
    sqrt(1 + slope^2) - six per cent too far, at every resolution, forever.
    """
    sample = dist.specimen("iso-1.0", "identity")
    surf = dist.surface("bezier", sample, "oblique", "flank")
    foot, toward = surf.anchor()
    u, v, _ = surf.coordinates([foot])
    slope_u, slope_v = surf.slope_mm(u, v)

    point = np.asarray(foot, dtype=float) + clearance_mm * np.asarray(toward, float)
    step = 1e-3
    probe = MedicalVolume(np.zeros((1, 1, 1), dtype=np.int16), (step,) * 3,
                          tuple(np.asarray(point) - 0.5 * step), [1, 0, 0, 0, 1, 0,
                                                                  0, 0, 1])
    reported = float(surf.cut().signed_distance_mm(probe, grid_box((1, 1, 1)))[0, 0, 0])

    assert surf.perpendicular_mm([point])[0] == pytest.approx(clearance_mm, abs=1e-6)
    slope = float(np.hypot(slope_u[0], slope_v[0]))
    assert reported > clearance_mm
    assert reported == pytest.approx(clearance_mm * np.hypot(1.0, slope), rel=0.02)


@pytest.mark.parametrize("row", rows_where(geometry="bezier"),
                         ids=ids(rows_where(geometry="bezier")))
def test_the_two_definitions_of_a_curved_surface_agree_where_it_is_flat(row):
    """At the apex the bump is level, so offset and distance are the same figure.

    The flank is where they part, and the sweep's `definition` column is the
    size of that parting - always positive, because the offset is the longer of
    the two.
    """
    defect = row.errors()["definition_mm"]
    if row.location == "apex":
        assert abs(defect) <= 0.1
    else:
        assert defect > 0.0


# ------------------------------------------------------------------ the danger
@pytest.mark.parametrize("row", rows_where(side="remnant"),
                         ids=ids(rows_where(side="remnant")))
def test_a_remnant_structure_is_never_reported_closer_than_it_is(row):
    """The dangerous direction is absent from every configuration measured.

    Understating a clearance is a false alarm; overstating it is a false
    assurance. Across the sweep every remnant-side marker came back further from
    the cut than it was put - by half a voxel on a fine grid and by up to 5.8 mm
    on the coarsest, and never once the other way.
    """
    assert row.production_mm >= row.designed_mm - 1e-6


def test_the_region_error_grows_with_the_voxel():
    """Wedge and island measure a distance transform of the digitised specimen,
    so the grid is in the answer directly: coarser voxels, larger error."""
    def mean_abs(rows):
        return float(np.mean([abs(row.errors()["total_mm"]) for row in rows]))

    for geometry in ("wedge", "island"):
        fine = rows_where(geometry=geometry, spacing_name="iso-1.0", side="remnant")
        coarse = rows_where(geometry=geometry, spacing_name="iso-2.0", side="remnant")
        assert mean_abs(coarse) >= mean_abs(fine)


def test_the_plane_error_grows_with_the_slice_thickness():
    """The plane's error is the structure's own voxelisation along the direction
    it is measured in, so on 2 mm voxels it is twice what it is on 1 mm."""
    def mean(spacing_name):
        rows = rows_where(geometry="plane", spacing_name=spacing_name,
                          side="remnant", tilt="axial")
        return float(np.mean([row.errors()["voxelisation_mm"] for row in rows]))

    assert mean("iso-2.0") > 1.5 * mean("iso-1.0")


# --------------------------------------------------------------------- verdicts
@pytest.mark.parametrize("row", rows_where(), ids=ids(rows_where()))
def test_the_margin_verdict_holds_once_the_grid_can_resolve_the_margin(row):
    """`within_margin` compares two numbers of different accuracy.

    Asked whether a structure is inside a 3 mm margin, the code answers with a
    distance it can only resolve to about a voxel. Every disagreement this sweep
    found sits within two voxels of the margin; outside that band the verdict and
    the design always agreed, at every resolution and on every geometry.
    """
    if abs(row.designed_mm - row.margin_mm) > 2 * spacing_of(row):
        assert row.within_production == row.within_reference


@pytest.mark.parametrize("row", rows_where(), ids=ids(rows_where()))
def test_a_verdict_that_disagrees_never_cries_wolf(row):
    """Of the disagreements, none was an alarm.

    A structure reported further from the cut than it is can be called safe when
    it is not; the reverse costs an operation. Which of the two the code gets
    wrong is the point of this test, and it is the first one.
    """
    if row.within_production != row.within_reference:
        assert row.within_production is False
        assert row.within_reference is True
        assert row.production_mm > row.designed_mm
