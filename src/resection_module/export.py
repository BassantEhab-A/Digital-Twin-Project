"""Save a virtual resection: remnant + resected meshes and a JSON report."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from src.mesh_module.surface import save_surface
from src.resection_module.cut_assessment import unknown_report
from src.resection_module.safety import DISCLAIMER
from src.resection_module.split import save_mask_like_reference, verify_saved_masks


def export_resection(result, out_dir, safety=None, condition=None,
                     formats=(".vtp", ".stl"), extra_meshes=None,
                     reference_mask_path=None) -> dict:
    """Write remnant.*, resected.* and resection_report.json into out_dir.

    extra_meshes : {name: vtkPolyData} also written as <name>.vtp
                   (e.g. the freehand contour and cutting surface).
    reference_mask_path : the ORIGINAL liver segmentation file. If the result
                   is validated, removed_mask.nii.gz / remnant_mask.nii.gz are
                   written on its grid and orientation, re-read and checked to
                   partition it voxel for voxel.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, poly in (("remnant", result.retained), ("resected", result.removed)):
        if poly.GetNumberOfPoints() == 0:
            continue
        for ext in formats:
            path = out_dir / f"{name}{ext}"
            save_surface(poly, path)
            written[f"{name}{ext}"] = path

    for name, poly in (extra_meshes or {}).items():
        if poly is not None and poly.GetNumberOfPoints():
            path = out_dir / f"{name}.vtp"
            save_surface(poly, path)
            written[f"{name}.vtp"] = path

    mask_check = None
    if getattr(result, "validated", False):
        paths = {}
        for name, vol in (("removed_mask", result.removed_mask),
                          ("remnant_mask", result.remnant_mask)):
            path = out_dir / f"{name}.nii.gz"
            save_mask_like_reference(vol, path, reference_mask_path)
            written[path.name] = paths[name] = path
        if reference_mask_path is not None and Path(reference_mask_path).exists():
            mask_check = verify_saved_masks(paths["removed_mask"], paths["remnant_mask"],
                                            reference_mask_path)

    report = result.to_dict()
    if mask_check is not None:
        report["saved_mask_check"] = mask_check.to_dict()
    report["created"] = datetime.now().isoformat(timespec="seconds")
    report["coordinate_system"] = "LPS mm (+X left, +Y posterior, +Z superior)"
    if condition is not None:
        report["liver_condition"] = condition
    if safety is not None:
        report.update(safety_level=safety.level,
                      safety_threshold_percent=safety.threshold_percent,
                      safety_message=safety.message,
                      safety_vascular_level=safety.vascular_level or "NOT ASSESSED")
    report.setdefault("cut_assessment", unknown_report("The vessels were not assessed."))
    report["disclaimer"] = DISCLAIMER
    report_path = out_dir / "resection_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    written["resection_report.json"] = report_path
    if mask_check is not None and not mask_check.passed:
        raise ValueError("Saved masks failed verification: " + " ".join(mask_check.messages))
    return written
