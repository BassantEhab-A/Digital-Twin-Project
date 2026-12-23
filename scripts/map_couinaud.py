"""Map the vascular graphs of one results folder onto the Couinaud segments.

Usage (from the project root), after scripts.build_vascular_graphs:

    python -m scripts.map_couinaud results/3Dircadb1.1

Reads  vascular/portal_graph.json, vascular/hepatic_graph.json, liver_segment_1..8
       and liver (without it, the liver is the union of the segments).
Writes, for each system separately, in vascular/:
    <kind>_couinaud.json                 segments and territory volumes of every edge
    <kind>_territories_approx.nii.gz     nearest-branch territories (GEOMETRIC
                                         APPROXIMATION); value = "label" in the JSON

Exit codes: 0 every available graph was mapped, 1 at least one was not.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from src.core.medical_volume import MedicalVolume
from src.io.nifti_io import load_nifti, save_nifti
from src.vascular_module import (SEGMENTS, SegmentMap, estimate_territories, load_graph,
                                 map_hepatic_edges, map_portal_edges)

MAPPERS = {"portal": map_portal_edges, "hepatic": map_hepatic_edges}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case_dir", type=Path, help="e.g. results/3Dircadb1.1")
    args = parser.parse_args(argv)
    folder = args.case_dir / "vascular"
    try:
        paths = {n: args.case_dir / f"liver_segment_{n}.nii.gz" for n in SEGMENTS}
        masks = {n: load_nifti(str(p)) for n, p in paths.items() if p.exists()}
        if not masks:
            raise ValueError(f"No Couinaud mask (liver_segment_1..8) in {args.case_dir}: segment "
                             "them in the app first.")
        segments = SegmentMap.from_masks(masks)
        liver_path = args.case_dir / "liver.nii.gz"
        grid = segments.volume
        liver = (load_nifti(str(liver_path)) if liver_path.exists() else
                 MedicalVolume((segments.labels > 0).astype(np.uint8), grid.spacing, grid.origin,
                               grid.direction))
        if not liver.geometry_matches(grid):
            raise ValueError("The liver mask is not on the grid of the Couinaud masks.")
    except (ValueError, RuntimeError, OSError) as error:
        print(f"STOPPED - {error}", file=sys.stderr)
        return 1
    for warning in segments.warnings:
        print(f"WARNING: {warning}")

    built = failed = 0
    for kind, mapper in MAPPERS.items():
        path = folder / f"{kind}_graph.json"
        if not path.exists():
            print(f"{kind}: no graph - UNKNOWN, not mapped.")
            continue
        try:
            graph = load_graph(path)
            edges, territories = mapper(graph, segments), estimate_territories(graph, liver)
        except ValueError as error:
            failed += 1
            print(f"{kind}: NOT MAPPED - {error}", file=sys.stderr)
            continue
        built += 1
        volume_name = f"{kind}_territories_approx.nii.gz"
        report = dict(
            schema="couinaud_map/1", kind=kind, graph_file=path.name,
            graph_sha256=graph.fingerprint(), edges=edges,
            territories=dict(label=territories.label, kind=territories.kind,
                             volume_file=volume_name,
                             liver_source="liver.nii.gz" if liver_path.exists()
                             else "union of the Couinaud masks",
                             rows=territories.rows),
            warnings=segments.warnings + territories.warnings)
        save_nifti(territories.labels, str(folder / volume_name))
        target = folder / f"{kind}_couinaud.json"
        target.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
        counts = ", ".join(f"{n} {s}" for s, n in Counter(e["status"] for e in edges).items())
        print(f"{kind}: {counts} -> {target}")
        print(f"  {territories.kind} territories: {territories.label}")
        for warning in territories.warnings:
            print(f"  WARNING: {warning}")
    return 0 if built and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
