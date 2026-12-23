"""Import the expert vessel masks of one 3D-IRCADb-01 case.

Usage (from the project root):

    python -m scripts.import_ircadb_masks "C:/data/3Dircadb1.1"

Writes into results/<case>/:
    portal_vein.nii.gz, hepatic_vein.nii.gz
    expert_import/ivc.nii.gz, other_veins.nii.gz   (what was separated, for review)
    expert_import/hepatic_roots.nii.gz             (where each vein joins the IVC: 1, 2, ...)
    expert_import/import_report.json               (sources, status, hepatic roots)

Every mask is checked against PATIENT_DICOM before anything is written.
Exit codes: 0 imported, 1 stopped (nothing written).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.core.case_manager import CaseManager
from src.io.dicom_io import load_dicom
from src.io.ircadb_masks import (LIVER_NAMES, PORTAL_NAMES, VENOUS_NAMES, find_dataset_folder,
                                 find_mask, load_mask)
from src.io.nifti_io import save_nifti
from src.segmentation_module.venous_split import split_venous_system


def import_case(case_dir) -> dict:
    """Import one case and return the report. Raises before writing if anything is wrong."""
    case_dir = Path(case_dir).resolve()
    if Path.cwd() == case_dir or case_dir in Path.cwd().parents:
        raise ValueError("Run this from the project folder: the dataset is read-only.")
    ct_dir = find_dataset_folder(case_dir, "PATIENT_DICOM")
    masks_dir = find_dataset_folder(case_dir, "MASKS_DICOM")
    folders = {role: find_mask(masks_dir, names) for role, names in
               (("liver", LIVER_NAMES), ("portal", PORTAL_NAMES), ("venous", VENOUS_NAMES))}
    if folders["portal"] is None and folders["venous"] is None:
        raise FileNotFoundError(f"No portal or venous mask in {masks_dir}")

    ct = load_dicom(str(ct_dir))
    masks = {role: load_mask(folder, ct) for role, folder in folders.items() if folder}

    report = dict(source_masks={role: folder.name if folder else None
                                for role, folder in folders.items()},
                  portal_inflow=dict(status="AVAILABLE"),
                  hepatic_outflow=dict(status="AVAILABLE"),
                  hepatic_roots=[],
                  coordinate_system="LPS mm (+X left, +Y posterior, +Z superior)")
    structures, review = {}, {}

    if "portal" in masks and masks["portal"].voxel_data.any():
        structures["portal_vein"] = masks["portal"]
    else:
        report["portal_inflow"] = dict(status="UNKNOWN", reason="No usable portal vein mask.")

    try:
        if "venous" not in masks:
            raise ValueError(f"No {' / '.join(VENOUS_NAMES)} mask.")
        if "liver" not in masks:
            raise ValueError("No liver mask, which is needed to separate the IVC.")
        split = split_venous_system(masks["venous"], masks["liver"])
        structures["hepatic_vein"] = split.hepatic_vein
        review = dict(ivc=split.ivc, other_veins=split.other_veins,
                      hepatic_roots=split.root_labels)
        report["hepatic_roots"] = split.roots
        report["venous_split"] = split.stats
    except ValueError as error:
        report["hepatic_outflow"] = dict(status="UNKNOWN", reason=str(error))
    if not structures:
        raise ValueError("Neither the portal nor the venous mask is usable.")

    manager = CaseManager()
    manager.set_dicom_case(ct_dir, ct)
    report["case"] = manager.case_name
    for key in ("portal_vein", "hepatic_vein"):
        if key not in structures and manager.get_mask_path(key).exists():
            raise ValueError(f"{manager.get_mask_path(key)} is left from an earlier import, but "
                             "this import could not produce it. Remove it first.")

    review_dir = manager.get_results_directory() / "expert_import"
    review_dir.mkdir(exist_ok=True)
    for key, volume in structures.items():
        save_nifti(volume, str(manager.get_mask_path(key)))
    for name, volume in review.items():
        save_nifti(volume, str(review_dir / f"{name}.nii.gz"))
    (review_dir / "import_report.json").write_text(json.dumps(report, indent=2),
                                                   encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case_dir", type=Path, help="one case folder, e.g. 3Dircadb1.1")
    args = parser.parse_args(argv)
    try:
        report = import_case(args.case_dir)
    except (ValueError, OSError) as error:
        print(f"STOPPED - nothing was imported.\n{error}", file=sys.stderr)
        return 1

    print(f"\nImported {report['case']} (masks: {report['source_masks']})")
    for name in ("portal_inflow", "hepatic_outflow"):
        entry = report[name]
        print(f"  {name}: {entry['status']}" + (f" - {entry['reason']}" if "reason" in entry else ""))
    for key, value in report.get("venous_split", {}).items():
        print(f"  {key}: {value:.1f}" if isinstance(value, float) else f"  {key}: {value}")
    for number, root in enumerate(report["hepatic_roots"], start=1):
        print(f"  root {number}: LPS {root['point_lps']} mm, "
              f"contact diameter {root['contact_diameter_mm']} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
