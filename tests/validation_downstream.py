"""A2 Step 4: where the distance errors of `validation_distance` end up.

`signed_distance_mm` is not a number the user is shown; it is an ingredient. The
figures that reach a plan are built on top of it, and each of them makes its own
decision about what a distance means:

    structure_margins           the nearest voxel of a structure to the surface
    margin_violation_warnings   a sentence per structure inside the margin
    margin_band_cm3             how much liver the cut leaves at risk
    resectogram.distance_mm     the distance painted on every pixel of the cut face
    resectogram surface         where the picture thinks the cut face is

This module measures each of those against the same independent specimen the
distance experiment builds - a known liver, a known surface, a marker whose
clearance is verified before it is measured - and runs it through the real entry
point (`ResectionEngine.plan`), so the figures compared are the ones the report
and the panes print.

Four cases, because one number cannot classify an output:

  margin       an ordinary marker, inside and outside the asked-for margin, at
               two resolutions, both tilts and all four geometries.
  transection  a structure the surface runs through, wider than the margin - the
               case that shows what a distance to a structure's *wall* does when
               the question asked was about the structure.
  off-map      a structure lying on the cutting surface but outside the
               neighbourhood the distance maps are computed over.
  no-op        a cut that misses the liver, so the region its transform is asked
               to describe is empty.

Two findings are called disagreement when they would carry a different
decision, not when they differ by a digit: a distance may be out by half a
voxel before it counts as wrong, because nothing on this grid can be resolved
finer than that, and a band volume or an area is counted rather than measured.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.resection_module.distance_maps import DEFAULT_MARGIN_MM
from src.resection_module.geometry import bounding_box, with_voxel_data
from src.resection_module.resection_engine import ResectionEngine
import validation_reference as ref
from validation_distance import (
    MARKER_RADIUS_MM,
    MARGIN_MM,
    Marker,
    SPACINGS,
    Specimen,
    digitise_sphere,
    liver_box_centre_mm,
    place_marker,
    signed_distance_2d_to_polygon,
    specimen,
    surface,
    verify_placement,
)

STRUCTURE_KEY = "liver_vessels"                 # the channel these cases fill
STRUCTURE_CHANNEL = "hepatic_veins"

# Two resolutions an abdominal CT actually comes at. Both tilts, four geometries
# and four clearances is enough to say which of the errors below the grid causes
# and which the maths does, without spending the run on the third and fourth.
DOWNSTREAM_SPACINGS = ("iso-1.0", "iso-2.0")
DOWNSTREAM_GEOMETRIES = ("plane", "bezier", "wedge", "island")
DOWNSTREAM_LOCATION = {"plane": "face", "bezier": "flank", "wedge": "face",
                       "island": "wall"}
DOWNSTREAM_GAPS = (5.0, 2.0, 1.0, 0.2)

# A vessel wide enough that the cut can be inside it while being further than
# the margin from its wall - the only arrangement that shows what the resectogram
# paints for a transected structure.
BIG_RADIUS_MM = 8.0

# How far past the liver a marker or a cut is put to leave the maps'
# neighbourhood. The crop reaches DEFAULT_MARGIN_MM beyond the liver's box, whose
# own faces reach ~22 mm beyond its centre, so 55 mm is out of reach of the maps
# while still inside the 70 mm array these two cases build.
OFF_MAP_MM = 55.0
NO_CUT_MM = 60.0
WIDE_PAD_MM = 70.0


@dataclass(frozen=True)
class Finding:
    """One downstream number: production's answer, the reference's, and the
    gap that matters between them."""

    case: str
    geometry: str
    tilt: str
    spacing_name: str
    gap_mm: float
    output: str
    production: float          # nan when production gives no answer at all
    reference: float
    unit: str
    note: str = ""
    tolerance: float | None = None      # None derives it from the unit

    @property
    def error(self) -> float:
        return self.production - self.reference

    @property
    def limit(self) -> float:
        """The most this grid could be wrong before anything is being measured.

        Distances are allowed the quantisation of the arrangement being read:
        half a voxel for a figure taken at voxel centres (a structure's own
        digitisation), a whole voxel diagonal for a figure read by sampling a
        field at the centre nearest to an arbitrary point - once for the mask
        that was digitised, once for the reading that snapped to a centre.
        Volumes and areas are allowed a few per cent, because they count voxels
        or pixels rather than measuring them.
        """
        if self.tolerance is not None:
            return self.tolerance
        spacing = SPACINGS[self.spacing_name]
        if self.unit == "mm":
            return 0.5 * max(spacing)
        if self.unit == "cm3":
            return 0.05 + 0.02 * abs(self.reference)
        if self.unit == "cm2":
            return 0.05 + 0.05 * abs(self.reference)
        return 0.5                              # a count, or a 0/1 verdict

    @property
    def agreed(self) -> bool:
        """Whether the two figures would carry the same decision."""
        if not np.isfinite(self.production):
            return not np.isfinite(self.reference)     # both blank is agreement
        return abs(self.error) <= self.limit


# ------------------------------------------------------------------ references
def reference_band_cm3(surf, sample: Specimen, margin_mm: float) -> float:
    """Liver tissue whose true distance to the mathematical surface is within
    the margin - the sentence `margin_band_cm3` is there to support.

    Counted on voxel centres, because a mask has nothing else: what is being
    tested is which voxels the predicate selects, not whether the organ is round.
    """
    centres = sample.centres_of(sample.liver)
    inside = surf.perpendicular_mm(centres) <= margin_mm
    return float(np.count_nonzero(inside)) * sample.voxel_mm3 / 1000.0


def reference_face_distances(points, marker) -> tuple:
    """Two references for one pixel, because two questions get asked of it.

    `signed` is the perpendicular distance from the surface point to the
    structure's wall, magnitude only - exactly what the production field holds,
    so it is the reference for "is the number on this pixel right".
    `touching` is whether the cut face is inside the structure at all, which is
    the question `at_risk_cm2` is read as answering.
    """
    rho = np.linalg.norm(np.asarray(points, dtype=float)
                         - np.asarray(marker.centre_mm, dtype=float), axis=-1)
    return np.abs(rho - marker.radius_mm), rho <= marker.radius_mm


# --------------------------------------------------------------------- the plan
def build_plan(sample: Specimen, cut, marker, margin_mm: float):
    """One real plan of one real case, through the engine the GUI uses."""
    masks = {
        "liver": with_voxel_data(sample.ct, sample.liver.astype(np.uint8)),
        STRUCTURE_KEY: with_voxel_data(sample.ct, marker.mask.astype(np.uint8)),
    }
    engine = ResectionEngine(sample.ct, masks)
    return engine.plan(cut, margin_mm=margin_mm), engine


def entry_for(result, channel: str = STRUCTURE_CHANNEL):
    """The report's line for one channel, or None when it has no line."""
    return next((item for item in result.structure_margins
                 if item["channel"] == channel), None)


def warning_count(result) -> int:
    """How many structures the plan told the user are inside the margin."""
    return len([line for line in result.warnings if "inside the" in line])


def case_rows(case: str, geometry: str, tilt: str, spacing_name: str,
              gap_mm: float, result, surf, sample, marker,
              margin_mm: float) -> list:
    """Every downstream number of one planned case, against its reference."""
    rows = []
    entry = entry_for(result)
    rows.append(Finding(case, geometry, tilt, spacing_name, gap_mm,
                        "structure_margins.distance_mm",
                        float(entry["distance_mm"]) if entry else float("nan"),
                        gap_mm, "mm",
                        "production has no line for this structure at all"
                        if entry is None else ""))
    rows.append(Finding(case, geometry, tilt, spacing_name, gap_mm,
                        "structure_margins.within_margin",
                        float(entry["within_margin"]) if entry else float("nan"),
                        float(gap_mm < margin_mm), "count",
                        "reference 1 = the structure really is inside the margin"))

    rows.append(Finding(case, geometry, tilt, spacing_name, gap_mm,
                        "margin_violation_warnings", float(warning_count(result)),
                        float(gap_mm < margin_mm), "count"))
    band_reference = reference_band_cm3(surf, sample, margin_mm)
    # The band is a threshold on a computed distance, so the voxels sitting
    # exactly on its boundary belong to it or not by round-off. On a plane that
    # boundary is itself a plane, so it is hundreds of voxels rather than a
    # stray few: the honest tolerance is that shell, stated rather than hidden.
    band_shell = (reference_band_cm3(surf, sample, margin_mm + 1e-6)
                  - band_reference)
    rows.append(Finding(case, geometry, tilt, spacing_name, gap_mm,
                        "margin_band_cm3",
                        float(result.measurements["margin_band_cm3"]),
                        band_reference, "cm3",
                        f"{band_shell:.3f} cm3 of liver sits exactly on the "
                        f"band's own boundary",
                        tolerance=max(0.02 * abs(band_reference), band_shell)))

    rg = result.resectogram
    points = rg.points_mm()
    signed_ref, touching_ref = reference_face_distances(points, marker)
    drawn = rg.crossed & rg.on_liver
    pixel_cm2 = rg.pixel_mm ** 2 / 100.0
    # A pixel's distance is read by snapping an arbitrary surface point to the
    # nearest voxel of the map, so its own resolution is the diagonal of one.
    quantisation = float(np.linalg.norm(SPACINGS[spacing_name]))

    # A cut that never meets the liver draws no face at all. Nothing can be
    # compared then, and blank is the right answer, so the reference for those
    # rows is blank too rather than a zero the comparison would fail.
    drawn_mm = 0.0 if drawn.any() else float("nan")
    position_mm = float(np.max(np.abs(surf.perpendicular_mm(points[drawn])))) \
        if drawn.any() else float("nan")
    rows.append(Finding(case, geometry, tilt, spacing_name, gap_mm,
                        "resectogram.surface_position_mm", position_mm, drawn_mm,
                        "mm", "how far the drawn cut face is from the real one",
                        tolerance=float(np.max(SPACINGS[spacing_name]))))

    both = drawn & np.isfinite(rg.distance_mm)
    pixel_error = float(np.max(np.abs(rg.distance_mm[both] - signed_ref[both]))) \
        if both.any() else float("nan")
    rows.append(Finding(case, geometry, tilt, spacing_name, gap_mm,
                        "resectogram.distance_mm worst pixel", pixel_error, drawn_mm,
                        "mm", "the same quantity, per pixel",
                        tolerance=quantisation))

    reference_nearest = float(np.min(signed_ref[both])) if both.any() else float("nan")
    distances = rg.distance_mm[both]
    rows.append(Finding(case, geometry, tilt, spacing_name, gap_mm,
                        "resectogram.nearest_structure_mm",
                        float(np.nanmin(distances)) if distances.size else float("nan"),
                        reference_nearest, "mm", tolerance=quantisation))
    rows.append(Finding(case, geometry, tilt, spacing_name, gap_mm,
                        "resectogram.at_risk_cm2",
                        float(rg.violated_mask().sum()) * pixel_cm2,
                        float((both & (signed_ref < margin_mm)).sum()) * pixel_cm2,
                        "cm2", "against the signed reference"))
    rows.append(Finding(case, geometry, tilt, spacing_name, gap_mm,
                        "resectogram.at_risk_cm2 transected",
                        float(rg.violated_mask().sum()) * pixel_cm2,
                        float((both & touching_ref).sum()) * pixel_cm2, "cm2",
                        "against the area a surgeon reads it as"))
    return rows


# ----------------------------------------------------------------------- cases
def margin_case(geometry: str, tilt: str, spacing_name: str, gap_mm: float,
                margin_mm: float = MARGIN_MM, location: str = None,
                side: str = "remnant") -> list:
    """One ordinary marker at one known clearance, planned and pictured."""
    sample = specimen(spacing_name, "identity")
    surf = surface(geometry, sample, tilt, location or DOWNSTREAM_LOCATION[geometry])
    marker = place_marker(sample, surf, side, gap_mm)
    if not verify_placement(sample, surf, marker, surf.cut()).ok:
        return []
    result, _ = build_plan(sample, surf.cut(), marker, margin_mm)
    rows = case_rows("margin", geometry, tilt, spacing_name, gap_mm, result,
                     surf, sample, marker, margin_mm)
    if geometry == "island":
        rows.append(Finding("margin", geometry, tilt, spacing_name, gap_mm,
                            "resectogram.is_on_the_wall_mm",
                            _wall_distance_mm(surf, result.resectogram), 0.0, "mm",
                            "the lateral face the picture is meant to show"))
    return rows


def _wall_distance_mm(surf, rg) -> float:
    """How far the drawn pixels are from the island's wall, in millimetres.

    The swept island's cut face is its lateral wall, but the resectogram walks
    each column along the frame normal and reports the first crossing - the near
    cap. Measured as the in-plane distance to the closed polygon the wall is:
    zero for a point on the wall, the island's own radius for a point on the cap.
    """
    points = rg.points_mm()[rg.crossed & rg.on_liver]
    if not len(points):
        return float("nan")
    u, v, _ = surf.coordinates(points)
    wall_u, wall_v, _ = surf.coordinates(surf.control_points)
    return float(np.max(np.abs(signed_distance_2d_to_polygon(
        np.stack([u, v], axis=-1), np.stack([wall_u, wall_v], axis=-1)))))


def transection_case(geometry: str = "plane", tilt: str = "oblique") -> list:
    """A vessel the cut runs through, wider than the margin.

    The marker's centre goes on the surface - not its skin, as everywhere else
    here - so every point of the cut face inside it is *in* the structure: its
    true distance is 0 and the whole transected disc is at risk. The distance
    painted instead is to the wall, which is largest at the middle of the vessel,
    so the riskiest part of the face is the part the margin test lets through.
    """
    sample = specimen("iso-1.0", "identity")
    surf = surface(geometry, sample, tilt, DOWNSTREAM_LOCATION[geometry])
    centre = surf.anchor()[0]
    mask = digitise_sphere(sample.centres_mm, centre, BIG_RADIUS_MM)
    if not mask.any() or np.any(mask & ~sample.liver):
        raise AssertionError("the transecting marker does not fit this liver")
    on_specimen = surf.in_specimen(sample.centres_of(mask))
    if not (on_specimen.any() and (~on_specimen).any()):
        raise AssertionError("the transecting marker does not straddle the surface")
    marker = Marker(side="crossing", gap_mm=0.0, centre_mm=np.asarray(centre, float),
                    radius_mm=BIG_RADIUS_MM, mask=mask,
                    indices_zyx=np.argwhere(mask))
    result, _ = build_plan(sample, surf.cut(), marker, MARGIN_MM)
    rows = case_rows("transection", geometry, tilt, "iso-1.0", 0.0, result,
                     surf, sample, marker, MARGIN_MM)
    rg = result.resectogram
    _, touching = reference_face_distances(rg.points_mm(), marker)
    transected = rg.crossed & rg.on_liver & touching
    codes = {layer.structure: code
             for code, layer in enumerate(rg.layers) if layer.structure}
    labelled = transected & (rg.tissue == codes[STRUCTURE_KEY])
    rows.append(Finding("transection", geometry, tilt, "iso-1.0", 0.0,
                        "resectogram.at_risk inside transected",
                        float((rg.violated_mask() & labelled).sum())
                        * rg.pixel_mm ** 2 / 100.0,
                        float(labelled.sum()) * rg.pixel_mm ** 2 / 100.0, "cm2",
                        "of the face labelled as running through the structure, "
                        "how much the margin test also calls at risk"))
    return rows


def off_map_case(tilt: str = "axial") -> list:
    """A structure on the cutting surface, outside the maps' neighbourhood.

    A plane is infinite, so the cut surface can run through a vessel that lies
    beyond the liver's box, and `compute_distance_maps` leaves out any channel
    whose mask is empty inside the crop it chose. The reference is the same plane
    evaluated at the marker: 0 mm, inside the margin, a warning owed.
    """
    sample = specimen("iso-1.0", "identity", pad_mm=WIDE_PAD_MM)
    surf = surface("plane", sample, tilt, "face")
    centre = surf.point + OFF_MAP_MM * surf.u_axis
    mask = digitise_sphere(sample.centres_mm, centre, MARKER_RADIUS_MM)
    if not mask.any():
        raise AssertionError("the off-map marker has no voxels in the wide array")
    marker = Marker(side="remnant", gap_mm=0.0, centre_mm=centre,
                    radius_mm=MARKER_RADIUS_MM, mask=mask,
                    indices_zyx=np.argwhere(mask))
    true_mm = float(np.min(surf.perpendicular_mm(sample.centres_of(mask))))

    result, engine = build_plan(sample, surf.cut(), marker, MARGIN_MM)
    rows = case_rows("off-map", "plane", tilt, "iso-1.0", true_mm, result,
                     surf, sample, marker, MARGIN_MM)
    maps = engine.distance_maps(margin_mm=DEFAULT_MARGIN_MM)
    rows.append(Finding("off-map", "plane", tilt, "iso-1.0", true_mm,
                        "distance_maps.has_channel",
                        float(maps.has(STRUCTURE_CHANNEL)), 1.0, "count",
                        "the channel this structure would be reported under"))
    rows.append(Finding("off-map", "plane", tilt, "iso-1.0", true_mm,
                        "distance_maps.beyond_crop_mm",
                        _beyond_maps_mm(sample, maps, centre), 0.0, "mm",
                        "how far outside the neighbourhood the maps cover the "
                        "structure sits; the reference is the reach itself"))
    return rows


def _beyond_maps_mm(sample: Specimen, maps, centre_mm) -> float:
    """How far outside the maps' crop a patient point sits, in millimetres.

    The crop is an index box, so on an identity-frame grid it is a patient box
    too and the excess past its faces is exact: that is the distance the maps
    stop having any answer for. Positive means outside, 0 means inside.
    """
    if not np.allclose(sample.ct.direction_matrix, np.eye(3)):
        raise ValueError("this reach check is only exact on the identity frame")
    origin = np.asarray(sample.ct.origin, dtype=float)
    spacing = np.asarray(sample.ct.spacing, dtype=float)
    excess = []
    for axis in range(3):
        # (Z, Y, X) pairs, so the patient axis at index `axis` is box pair 4-2a.
        first, last = maps.bbox[4 - 2 * axis], maps.bbox[5 - 2 * axis]
        low = origin[axis] + first * spacing[axis]
        high = origin[axis] + (last + 1) * spacing[axis]
        excess.append(max(0.0, low - centre_mm[axis], centre_mm[axis] - high))
    return float(np.linalg.norm(excess))


def no_op_case(tilt: str = "oblique") -> list:
    """A cut that misses the liver, so its region is empty where it is measured.

    For a region cut the distance is a transform of the voxels it removes. When
    that set is empty the transform has no foreground at all, and every voxel of
    the map gets the same value - which then travels into `structure_margins` as
    a distance and into `margin_band_cm3` as a volume.
    """
    sample = specimen("iso-1.0", "identity", pad_mm=WIDE_PAD_MM)
    normal = ref.unit({"axial": (0, 0, 1), "oblique": (1, 2, 2)}[tilt])
    u_axis, _ = ref.in_plane_axes(normal)
    surf = surface("island", sample, tilt, "wall", shift_mm=NO_CUT_MM * u_axis)
    cut = surf.cut()

    # A witness structure in the middle of the liver: what the distance field
    # says about it is what the case is about, not how far it happens to be.
    centre = liver_box_centre_mm(sample)
    mask = digitise_sphere(sample.centres_mm, centre, MARKER_RADIUS_MM)
    marker = Marker(side="remnant", gap_mm=0.0, centre_mm=centre,
                    radius_mm=MARKER_RADIUS_MM, mask=mask,
                    indices_zyx=np.argwhere(mask))
    true_mm = float(np.min(surf.perpendicular_mm(sample.centres_of(mask))))

    result, _ = build_plan(sample, cut, marker, MARGIN_MM)
    rows = case_rows("no-op", "island", tilt, "iso-1.0", true_mm, result,
                     surf, sample, marker, MARGIN_MM)
    distance = cut.signed_distance_mm(sample.ct, bounding_box(sample.liver))
    values = np.unique(distance)
    rows.append(Finding("no-op", "island", tilt, "iso-1.0", true_mm,
                        "signed_distance_mm distinct values", float(len(values)),
                        1.0, "count",
                        f"a region with no voxels in it: the whole field is "
                        f"{_fmt(float(values[0]))} mm"))
    return rows


def rows_for_all_cases(spacings=DOWNSTREAM_SPACINGS, geometries=None,
                       tilts=("axial", "oblique"),
                       gaps=DOWNSTREAM_GAPS) -> list:
    """The whole audit: every ordinary case, then the three that break it."""
    rows = []
    for geometry in (geometries or DOWNSTREAM_GEOMETRIES):
        for spacing_name in spacings:
            for tilt in tilts:
                for gap_mm in gaps:
                    rows.extend(margin_case(geometry, tilt, spacing_name, gap_mm))
    rows.extend(transection_case())
    rows.extend(off_map_case())
    rows.extend(no_op_case())
    return rows


def table_text(rows) -> str:
    header = (f"{'case':11s}{'geometry':9s}{'tilt':8s}{'grid':9s}{'gap':>6s}"
              f"  {'output':34s}{'production':>12s}{'reference':>11s}"
              f"{'error':>10s}{'limit':>8s}  unit   agrees")
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row.case:11s}{row.geometry:9s}{row.tilt:8s}{row.spacing_name:9s}"
            f"{row.gap_mm:6.2f}  {row.output:34s}{_fmt(row.production):>12s}"
            f"{_fmt(row.reference):>11s}{_fmt(row.error):>10s}"
            f"{_fmt(row.limit):>8s}  {row.unit:6s}"
            f"{'yes' if row.agreed else 'NO':5s}  {row.note}")
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    return f"{value:.4g}"


def summary_text(rows) -> str:
    """Per output, how often production and the reference would disagree.

    The median rather than the mean: the sentinel a degenerate cut produces is
    one value of a size that would flatten everything else in the column, and it
    has a row of its own in the table above.
    """
    lines = [f"{'output':36s}{'n':>4s}{'NO':>5s}{'median |err|':>14s}"
             f"{'worst':>12s}  unit"]
    for output in sorted({row.output for row in rows}):
        sel = [row for row in rows if row.output == output]
        errors = sorted(abs(row.error) for row in sel if np.isfinite(row.error))
        lines.append(f"{output:36s}{len(sel):4d}"
                     f"{len([r for r in sel if not r.agreed]):5d}"
                     f"{(float(np.median(errors)) if errors else float('nan')):14.3f}"
                     f"{(float(np.max(errors)) if errors else float('nan')):12.3g}"
                     f"  {sel[0].unit}")
    return "\n".join(lines)


def design_text() -> str:
    """What is being compared, and against what."""
    lines = [
        f"cases: {len(DOWNSTREAM_GEOMETRIES)} geometries x "
        f"{len(DOWNSTREAM_SPACINGS)} grids x 2 tilts x {len(DOWNSTREAM_GAPS)} "
        f"clearances, then transection, off-map and no-op",
        f"plan: ResectionEngine.plan(cut, margin_mm={MARGIN_MM}) - the same call "
        f"the preview worker makes",
        f"structures: one sphere of radius {MARKER_RADIUS_MM} mm per case, in "
        f"channel '{STRUCTURE_CHANNEL}' (key '{STRUCTURE_KEY}')",
        f"band reference: liver voxels whose true distance to the mathematical "
        f"surface is <= {MARGIN_MM} mm, times the voxel volume",
        f"face reference: |pixel point - structure centre| - radius, and whether "
        f"that point is inside the structure at all",
        f"limits: half a voxel for a distance read at voxel centres, one voxel "
        f"diagonal for a distance sampled along the cut face",
        f"off-map marker {OFF_MAP_MM} mm past the liver along the surface; no-op "
        f"cut {NO_CUT_MM} mm past it; both in a {WIDE_PAD_MM} mm neighbourhood",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import time

    print(design_text())
    started = time.time()
    found = rows_for_all_cases()
    print()
    print(table_text(found))
    print()
    print(summary_text(found))
    print(f"\n{len(found)} findings, "
          f"{len([r for r in found if not r.agreed])} that do not agree, "
          f"in {time.time() - started:.1f} s")
