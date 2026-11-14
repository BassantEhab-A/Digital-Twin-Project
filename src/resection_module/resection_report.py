"""The resection report - plan Stage 6.

A planning session is only worth keeping if someone else can repeat it, so the
report writes down the four things that decide a result: the case geometry, the
cut's own parameters, the margin that was asked for and the resolution the
resectogram was sampled at. `resection_geometry.cut_from_parameters` rebuilds the
surface from the first two, which makes "re-run that plan" a real instruction
rather than a request to remember a slider position.

The numbers are research-planning measurements. The disclaimer is part of the
report, not of the UI, so a printout cannot lose it (plan §8.2).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.io.nifti_io import save_nifti
from src.resection_module.resection_geometry import cut_from_parameters

PLAN_VERSION = 1

DISCLAIMER = (
    "These are research-planning measurements computed from a segmentation. They "
    "are not an automated clinical recommendation and not a safety assessment: a "
    "margin measured against a mask that missed a lesion measures nothing."
)

# result attribute -> file stem for the masks a plan leaves on disk
EXPORT_MASKS = {
    "resected": "resected",
    "remaining": "remaining",
    "margin_band": "margin_band",
}


def build_report(result, engine, generated_utc: datetime | None = None) -> dict:
    """Everything a plan consists of, as plain JSON-able data.

    `result` is the plan as the engine made it, resectogram included: the report
    describes that object and cannot therefore quote different numbers from the
    ones the user was shown.
    """
    volume = engine.ct_volume
    case = {
        "shape_zyx": list(map(int, volume.voxel_data.shape)),
        "spacing_xyz": [float(s) for s in volume.spacing],
        "origin_xyz": [float(o) for o in volume.origin],
        "direction": [float(d) for d in volume.direction],
        "voxel_mm3": result.measurements.get("voxel_mm3"),
        "structures": {
            key: int((mask.voxel_data > 0).sum())
            for key, mask in sorted(engine.masks.items())
        },
    }
    return {
        "plan_version": PLAN_VERSION,
        "generated_utc": _stamp(generated_utc),
        "case": case,
        "cut": {"label": result.cut_label, "parameters": result.cut_parameters},
        "margin_mm": float(result.measurements.get("safety_margin_mm", 0.0)),
        "confirmed": bool(result.confirmed),
        "measurements": _plain(result.measurements),
        "structure_margins": _plain(result.structure_margins),
        "resectogram": _resectogram(result.resectogram)
                       if result.resectogram is not None else None,
        "warnings": list(result.warnings),
        "disclaimer": DISCLAIMER,
    }


def _resectogram(resectogram) -> dict:
    """The picture's numbers, plus what its rows, columns and layers mean."""
    return {
        **resectogram.statistics(),
        "rows": int(resectogram.shape[0]),
        "columns": int(resectogram.shape[1]),
        "tissue_layers": [layer.label for layer in resectogram.layers],
        "segments": [label for label in resectogram.segment_labels if label],
    }


MEASUREMENT_ROWS = (
    ("total_liver_cm3", "Total liver volume", " cm³"),
    ("resected_cm3", "Resected volume", " cm³"),
    ("resected_percent", "Resected share", " %"),
    ("remaining_cm3", "Future liver remnant", " cm³"),
    ("flr_percent", "FLR", " %"),
    ("margin_band_cm3", "Liver inside the margin", " cm³"),
)


def to_markdown(report: dict) -> str:
    """The same data as a page somebody can read without the application."""
    status = ("confirmed plan" if report["confirmed"]
              else "preview, not confirmed")
    lines = [
        "# Virtual liver resection plan",
        "",
        f"Generated {report['generated_utc']}. Plan version {report['plan_version']}.",
        "",
        "## Case geometry",
        "",
        *_bullet_rows([
            ("Voxel array (Z, Y, X)", _join(report["case"]["shape_zyx"])),
            ("Spacing (X, Y, Z) mm", _join(report["case"]["spacing_xyz"])),
            ("Origin (X, Y, Z) mm", _join(report["case"]["origin_xyz"])),
            ("Voxel volume", _fmt(report["case"]["voxel_mm3"], " mm³")),
            ("Segmented voxels", ", ".join(
                f"{key}: {count}" for key, count in report["case"]["structures"].items())
                or "none"),
        ]),
        "",
        "## Cutting surface",
        "",
        f"- Method: **{report['cut']['label']}**",
        f"- Status: {status}",
        f"- Margin asked for: {_fmt(report['margin_mm'], ' mm')}",
        f"- Parameters: `{json.dumps(report['cut']['parameters'], sort_keys=True)}`",
        "",
        "## Measurements",
        "",
        *_table([("Quantity", "Value")] + [
            (label, _fmt(report["measurements"].get(key), unit))
            for key, label, unit in MEASUREMENT_ROWS
            if report["measurements"].get(key) is not None
        ]),
        "",
        "## Structures against the cutting surface",
        "",
        _margin_table(report["structure_margins"]),
        "",
        "## Resectogram",
        "",
        _resectogram_section(report),
        "",
        "## Warnings",
        "",
        ("\n".join(f"- {warning}" for warning in report["warnings"]) or "- none"),
        "",
        f"> {report['disclaimer']}",
        "",
    ]
    return "\n".join(lines)


def write_report(directory, report, result=None) -> list:
    """Write `plan.json`, `plan.md` and the plan's masks into `directory`.

    One directory per case, overwritten on every export: scattering plans across
    timestamped folders would bury the patient data and nobody re-reads them.
    The report inside says when it was made. Returns the paths written.

    The masks are the plan's own voxels on the case's grid, so re-importing them
    puts the specimen, the remnant and the at-risk band back where they were.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    written = [directory / "plan.json", directory / "plan.md"]
    written[0].write_text(json.dumps(report, indent=2, sort_keys=True),
                          encoding="utf-8")
    written[1].write_text(to_markdown(report), encoding="utf-8")

    for attribute, stem in EXPORT_MASKS.items():
        volume = getattr(result, attribute, None)
        if volume is None:
            continue
        path = directory / f"{stem}.nii.gz"
        save_nifti(volume, str(path))
        written.append(path)
    return written


def plan_from_report(report: dict):
    """The cutting surface a report describes - the reproducible half of it."""
    return cut_from_parameters(report["cut"]["parameters"])


# ------------------------------------------------------------------- formatting
def _stamp(generated_utc) -> str:
    moment = generated_utc or datetime.now(timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _plain(value):
    """numpy scalars and arrays are not JSON: this is a report, not a tensor."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _fmt(value, unit: str = "") -> str:
    return "n/a" if value is None else f"{float(value):.2f}{unit}"


def _join(values) -> str:
    return ", ".join(f"{float(v):.2f}" if isinstance(v, float) else str(v)
                     for v in values)


def _bullet_rows(rows) -> list:
    return [f"- {label}: {value}" for label, value in rows]


def _table(rows) -> list:
    """A markdown table from rows of equal width, header first."""
    widths = len(rows[0])
    lines = ["| " + " | ".join(rows[0]) + " |",
             "| " + " | ".join(["---"] * widths) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return lines


def _margin_table(entries) -> str:
    if not entries:
        return "- no structure was close enough to measure (no margin, or none mapped)"
    rows = [("Structure", "Distance to surface", "Inside margin")]
    rows += [(entry["structure"],
              _fmt(entry["distance_mm"], " mm")
              + f" (± {_fmt(entry['resolution_mm'], '')} mm grid)",
              "yes" if entry["within_margin"] else "no")
             for entry in entries]
    return "\n".join(_table(rows))


def _resectogram_section(report: dict) -> str:
    statistics = report["resectogram"]
    if not statistics:
        return "- no resectogram was computed for this plan"

    rows = [
        ("Sampled", f"{statistics['rows']} x {statistics['columns']} pixels at "
                    f"{_fmt(statistics['pixel_mm'], ' mm')}"),
        ("Cut face on tissue", _fmt(statistics["projected_surface_cm2"], " cm²")),
        ("Cut face off the liver mask",
         _fmt(statistics["outside_liver_cm2"], " cm²")),
        ("Closest mapped structure to a sampled surface point",
         _fmt(statistics["nearest_structure_mm"], " mm")),
        ("Inside the margin", _fmt(statistics["at_risk_cm2"], " cm²")),
    ]
    lines = _bullet_rows(rows)
    for title, areas in (("Tissue the surface runs through",
                          statistics["area_by_tissue_cm2"]),
                         ("Segments crossed", statistics["area_by_segment_cm2"])):
        if areas:
            lines.append(f"- {title}: " + ", ".join(
                f"{label} {_fmt(cm2, ' cm²')}"
                for label, cm2 in sorted(areas.items())))
    return "\n".join(lines)
