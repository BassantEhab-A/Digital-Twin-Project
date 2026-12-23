"""Build the portal and hepatic vascular graphs of one results folder.

Usage (from the project root):

    python -m scripts.build_vascular_graphs results/3Dircadb1.1

Reads  portal_vein (or portal_vein_and_splenic_vein) and hepatic_vein, with
       liver (portal root), expert_import/hepatic_roots or an IVC mask (hepatic roots).
Writes vascular/portal_graph.json and vascular/hepatic_graph.json, never joined.

A root found wrongly can be given by hand, in LPS mm:
    --portal-root X Y Z        --hepatic-root X Y Z   (repeat for several)

Exit codes: 0 every available system was built, 1 at least one was not.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.core.structures import GRAPH_SOURCES
from src.io.nifti_io import load_nifti
from src.vascular_module import build_vascular_graph, save_graph

IVC_FILES = ("expert_import/ivc", "inferior_vena_cava")


def _first(folder, names):
    path = next((p for n in names if (p := folder / f"{n}.nii.gz").exists()), None)
    return path and load_nifti(str(path))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case_dir", type=Path, help="e.g. results/3Dircadb1.1")
    parser.add_argument("--liver", type=Path, help="liver mask, if not <case_dir>/liver.nii.gz")
    for kind in GRAPH_SOURCES:
        parser.add_argument(f"--{kind}-root", nargs=3, type=float, action="append",
                            metavar=("X", "Y", "Z"))
    args = parser.parse_args(argv)

    built, failed = 0, 0
    for kind, names in GRAPH_SOURCES.items():
        vessel = _first(args.case_dir, names)
        if vessel is None:
            print(f"{kind}: no vessel mask - UNKNOWN, no graph.")
            continue
        try:
            if kind == "portal":
                context = dict(liver=load_nifti(str(args.liver)) if args.liver
                               else _first(args.case_dir, ("liver",)))
            else:
                context = dict(root_labels=_first(args.case_dir, ("expert_import/hepatic_roots",)),
                               ivc=_first(args.case_dir, IVC_FILES))
            graph = build_vascular_graph(vessel, kind, manual_roots=getattr(args, f"{kind}_root"),
                                         **context)
        except (ValueError, OSError) as error:
            failed += 1
            print(f"{kind}: NOT BUILT - {error}", file=sys.stderr)
            continue
        built += 1
        path = save_graph(graph, args.case_dir / "vascular" / f"{kind}_graph.json")
        print(f"{kind}: {len(graph.roots)} root(s) [{graph.root_method}], "
              f"{len(graph.nodes_of('bifurcation'))} bifurcations, "
              f"{len(graph.nodes_of('endpoint'))} endpoints, {graph.total_length_mm:.0f} mm, "
              f"{len(graph.loops_broken)} loop(s) opened, "
              f"{len(graph.disconnected)} disconnected -> {path}")
        for root in graph.roots:
            print(f"  root {root.id}: LPS {root.point_lps} mm")
        for warning in graph.warnings:
            print(f"  WARNING: {warning}")
    return 0 if built and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
