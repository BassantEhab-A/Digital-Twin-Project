"""Expert against automatic vessel masks of 3D-IRCADb, for identical cuts.

Usage (from the project root), after scripts.segment_ircadb:

    python -m scripts.evaluate_vessels C:/data/3Dircadb1 --cases 1 12
    python -m scripts.evaluate_vessels C:/data/3Dircadb1 --tables-only

Writes in results/evaluation/: <case>/evaluation.json, <case>/<arm>_<kind>_graph.json,
and, from every case evaluated so far, cases.csv, cuts.csv and failures.csv.
Cases 18 and 19 are kept apart.

Exit codes: 0 no failure, 1 at least one output is missing (listed in failures.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from src.io.dicom_io import load_dicom
from src.io.ircadb_masks import (LIVER_NAMES, PORTAL_NAMES, VENOUS_NAMES, find_dataset_folder,
                                 find_mask, load_mask)
from src.io.nifti_io import load_nifti
from src.resection_module import LEVEL_RANK, CutContext, CutPlane, assess_cut
from src.segmentation_module.venous_split import split_venous_system
from src.vascular_module import build_vascular_graph, save_graph
from src.vascular_module.compare import centreline_in_mask, compare_graphs
from src.core.geometry import Frame

OUTPUT = Path("results/evaluation")
# expert   : expert vessels, expert liver (reference)
# automatic: as in the app, TotalSegmentator vessels and liver
# assisted : TotalSegmentator vessels, root found with the expert liver. It shows what
#            the vessel mask itself is worth when the automatic root cannot be found.
ARMS = ("expert", "automatic", "assisted")
SEPARATE = (18, 19)
LOW_COMPLETENESS = 50.0         # below it a case is listed as failed, though it ran

# (name, direction of the removed side in LPS, removed share of the liver volume)
CUTS = [(f"{name} {percent} %", direction, percent / 100.0)
        for name, direction in (("right", (-1, 0, 0)), ("left", (1, 0, 0)),
                                ("inferior", (0, 0, -1)))
        for percent in (10, 30, 50)]

HEPATIC_NOTE = ("no automatic hepatic vein mask exists: liver_vessels mixes portal and hepatic "
                "veins")


def group_of(number: int) -> str:
    return f"case {number} (separate)" if number in SEPARATE else "main"


def planes(liver) -> list:
    """The same cuts for every arm, placed by share of the expert liver volume."""
    frame = Frame(liver)
    points = frame.lps(np.argwhere(np.asarray(liver.voxel_data) > 0) * frame.spacing)
    found = []
    for name, direction, share in CUTS:
        level = float(np.quantile(points @ np.asarray(direction, float), 1.0 - share))
        found.append((name, CutPlane.make(level * np.asarray(direction, float), direction)))
    return found


def flag_change(expert: str, automatic: str) -> str:
    """How the automatic level differs from the expert level of the same cut."""
    if expert == automatic:
        return "same"
    if expert == "UNKNOWN":
        return "expert UNKNOWN"
    if automatic == "UNKNOWN":
        return "becomes UNKNOWN"
    return "lower" if LEVEL_RANK[automatic] < LEVEL_RANK[expert] else "higher"


def _masks(dataset, name, fail):
    """Expert masks from the dataset, automatic ones from <case>/auto; None if missing."""
    ct = load_dicom(str(find_dataset_folder(dataset / name, "PATIENT_DICOM")))
    folder = find_dataset_folder(dataset / name, "MASKS_DICOM")
    expert = {}
    for role, names in (("liver", LIVER_NAMES), ("portal", PORTAL_NAMES), ("venous", VENOUS_NAMES)):
        try:
            path = find_mask(folder, names)
            if path is None:
                raise ValueError(f"No {' / '.join(names)} mask in the dataset.")
            expert[role] = load_mask(path, ct)
        except (ValueError, RuntimeError, OSError) as error:
            fail("expert", f"{role} mask", error)
    automatic = {}
    for key in ("liver", "portal_vein_and_splenic_vein", "liver_vessels"):
        try:
            mask = load_nifti(str(OUTPUT / name / "auto" / f"{key}.nii.gz"))
            if not ct.geometry_matches(mask):
                raise ValueError("The mask is not on the grid of the CT.")
            if not np.any(mask.voxel_data):
                raise ValueError("The model found nothing (empty mask).")
            automatic[key] = mask
        except (ValueError, RuntimeError, OSError) as error:
            fail("automatic", f"{key} mask", str(error).strip().splitlines()[-1])
    return ct, expert, automatic


def evaluate_case(dataset: Path, number: int) -> dict:
    name, started = f"3Dircadb1.{number}", time.perf_counter()
    failures = []

    def fail(arm, stage, reason):
        failures.append(dict(case=number, group=group_of(number), arm=arm, stage=stage,
                             reason=str(reason).replace("\n", " ")))

    ct, expert, automatic = _masks(dataset, name, fail)
    row = dict(case=number, group=group_of(number), slice_mm=round(float(ct.spacing[2]), 2))
    result = dict(row=row, cuts=[], failures=failures)
    liver = expert.get("liver")
    if liver is None:
        return result                                   # no reference: nothing to compare

    graphs = {arm: {} for arm in ARMS}
    missing = {arm: {} for arm in ARMS}
    for arm in ARMS[1:]:
        missing[arm]["hepatic"] = HEPATIC_NOTE

    def build(arm, kind, vessel, **roots):
        if vessel is None:
            return                                      # its mask is already listed
        try:
            graph = build_vascular_graph(vessel, kind, **roots)
            graphs[arm][kind] = graph
            save_graph(graph, OUTPUT / name / f"{arm}_{kind}_graph.json")
        except ValueError as error:
            missing[arm][kind] = str(error)
            fail(arm, f"{kind} graph", error)

    build("expert", "portal", expert.get("portal"), liver=liver)
    if "venous" in expert:
        try:
            split = split_venous_system(expert["venous"], liver)
            build("expert", "hepatic", split.hepatic_vein, root_labels=split.root_labels)
        except ValueError as error:
            missing["expert"]["hepatic"] = str(error)
            fail("expert", "hepatic veins separated from the IVC", error)
    build("assisted", "portal", automatic.get("portal_vein_and_splenic_vein"), liver=liver)
    if "liver" in automatic:
        build("automatic", "portal", automatic.get("portal_vein_and_splenic_vein"),
              liver=automatic["liver"])
        a, b = (np.asarray(m.voxel_data) > 0 for m in (liver, automatic["liver"]))
        row["liver_dice"] = round(2.0 * float((a & b).sum()) / float(a.sum() + b.sum()), 3)

    for arm in graphs:
        for kind in ("portal", "hepatic"):
            graph = graphs[arm].get(kind)
            row[f"{arm}_{kind}"] = ("ok" if graph else "not available"
                                    if arm != "expert" and kind == "hepatic" else "FAILED")
            if graph:
                row[f"{arm}_{kind}_disconnected_ml"] = round(
                    sum(p["volume_ml"] for p in graph.disconnected), 2)
    reference = graphs["expert"].get("portal")
    for arm in ARMS[1:]:
        found = graphs[arm].get("portal")
        if not (reference and found):
            continue
        measures = compare_graphs(reference, found, liver)
        row.update({f"{arm}_portal_{k}": v for k, v in measures.items()})
        share = measures["completeness_percent"]
        if share is not None and share < LOW_COMPLETENESS:
            fail(arm, "portal graph too incomplete",
                 f"{share} % of the expert length is found (limit {LOW_COMPLETENESS:g} %).")
    if reference and "portal_vein_and_splenic_vein" in automatic:      # needs no root
        row["portal_mask_covers_portal_percent"] = centreline_in_mask(
            reference, automatic["portal_vein_and_splenic_vein"], liver)
    for kind, graph in graphs["expert"].items():
        if "liver_vessels" in automatic:
            row[f"liver_vessels_covers_{kind}_percent"] = centreline_in_mask(
                graph, automatic["liver_vessels"], liver)

    contexts = {arm: CutContext(liver, graphs[arm], missing=missing[arm]) for arm in ARMS}
    for arm, context in contexts.items():
        for kind in graphs[arm]:
            if kind in context.missing:                 # a graph that never enters the liver
                fail(arm, f"{kind} graph", context.missing[kind])
    for cut, plane in planes(liver):
        entry = dict(case=number, group=group_of(number), cut=cut)
        for arm, context in contexts.items():
            assessment = assess_cut(context, plane)
            entry[f"{arm}_level"] = assessment.level
            for kind in ("portal", "hepatic"):
                tree = assessment.trees[kind]
                entry[f"{arm}_{kind}_level"] = tree["level"]
                entry[f"{arm}_{kind}_affected_percent"] = tree["remnant_affected_percent"]
        for arm in ARMS[1:]:
            entry[f"{arm}_overall_change"] = flag_change(entry["expert_level"],
                                                         entry[f"{arm}_level"])
            entry[f"{arm}_portal_change"] = flag_change(entry["expert_portal_level"],
                                                        entry[f"{arm}_portal_level"])
        result["cuts"].append(entry)
    row["seconds"] = round(time.perf_counter() - started)
    return result


def write_table(path, rows) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns or ["case"], restval="")
        writer.writeheader()
        writer.writerows(rows)


def write_tables() -> list:
    """cases.csv, cuts.csv, failures.csv of every case evaluated so far; all failures."""
    results = [json.loads(p.read_text(encoding="utf-8"))
               for p in OUTPUT.glob("*/evaluation.json")]
    results.sort(key=lambda r: (r["row"]["case"] in SEPARATE, r["row"]["case"]))
    write_table(OUTPUT / "cases.csv", [r["row"] for r in results])
    write_table(OUTPUT / "cuts.csv", [c for r in results for c in r["cuts"]])
    failures = [f for r in results for f in r["failures"]]
    write_table(OUTPUT / "failures.csv", failures)
    return failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", type=Path, help="folder holding 3Dircadb1.1, 3Dircadb1.2, ...")
    parser.add_argument("--cases", type=int, nargs="+", default=list(range(1, 21)))
    parser.add_argument("--tables-only", action="store_true", help="only rewrite the tables")
    parser.add_argument("--no-tables", action="store_true",
                        help="evaluate only, e.g. to run several groups of cases at once")
    args = parser.parse_args(argv)
    for number in [] if args.tables_only else args.cases:
        try:
            result = evaluate_case(args.dataset, number)
        except Exception as error:                      # one bad case must not hide the others
            traceback.print_exc()
            result = dict(row=dict(case=number, group=group_of(number)), cuts=[], failures=[
                dict(case=number, group=group_of(number), arm="both", stage="evaluation stopped",
                     reason=f"{type(error).__name__}: {error}")])
        folder = OUTPUT / f"3Dircadb1.{number}"
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / "evaluation.tmp"             # complete or absent, never half written
        partial.write_text(json.dumps(result, indent=1), encoding="utf-8")
        partial.replace(folder / "evaluation.json")
        print(f"case {number}: {len(result['failures'])} failure(s), "
              f"{result['row'].get('seconds', '-')} s", flush=True)
    if args.no_tables:
        return 0
    failures = write_tables()
    for f in failures:
        print(f"FAILED case {f['case']} - {f['arm']} {f['stage']}: {f['reason']}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
