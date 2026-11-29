"""Build, validate and save the meshes of a case (no Qt)."""
from __future__ import annotations

from pathlib import Path

from src.core.stuctures import STRUCTURE_BY_KEY
from dataclasses import replace

from src.mesh_module.surface import (SurfaceOptions, build_surface_from_volume,
                                     prepare_mask_volume, save_surface)
from src.mesh_module.validation import validate_surface


def export_mask_mesh(mask_volume, ct_volume, out_dir, name, keep_largest=False,
                     options: SurfaceOptions | None = None, formats=(".vtp", ".stl")):
    """Mesh one mask, validate it against the CT, write mesh(es) + JSON report.

    Returns (MeshReport, {extension: Path}).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if options is None:
        options = SurfaceOptions(keep_largest=keep_largest)

    # Select the component once, then mesh and validate the same voxels.
    meshed = prepare_mask_volume(mask_volume, options.keep_largest)
    poly = build_surface_from_volume(meshed, replace(options, keep_largest=False))
    report = validate_surface(poly, meshed, ct_volume)

    paths = {}
    if poly.GetNumberOfPoints():
        for ext in formats:
            path = out_dir / f"{name}{ext}"
            save_surface(poly, path)
            paths[ext] = path
    report.to_json(out_dir / f"{name}_mesh_report.json")
    return report, paths


def export_case_meshes(case_manager, keys=("liver",), formats=(".vtp", ".stl")):
    """Export meshes for loaded masks of the current case into results/<case>/meshes/."""
    if case_manager.ct_volume is None:
        raise RuntimeError("No CT volume is loaded.")
    results = {}
    out_dir = case_manager.get_mesh_directory()
    for key in keys:
        mask = case_manager.masks.get(key)
        if mask is None:
            continue
        results[key] = export_mask_mesh(
            mask, case_manager.ct_volume, out_dir, key,
            keep_largest=STRUCTURE_BY_KEY[key].keep_largest, formats=formats,
        )
    return results
