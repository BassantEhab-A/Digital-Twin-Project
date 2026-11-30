"""Convert a segmentation mask into a validated surface mesh.

Usage (from the project root):

    python -m scripts.build_mesh --ct patient.nii.gz --mask results/patient/liver.nii.gz
    python -m scripts.build_mesh --ct dicom_folder/ --mask results/case/liver.nii.gz --out meshes/

Writes <out>/<name>.vtp, <out>/<name>.stl and <out>/<name>_mesh_report.json,
prints the closedness / alignment report, and exits with code 1 if any check
fails (so it can be used in batch scripts).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.io.dicom_io import load_dicom
from src.io.nifti_io import load_nifti
from src.mesh_module.export import export_mask_mesh
from src.mesh_module.surface import SurfaceOptions


def _load(path: Path):
    return load_dicom(str(path)) if path.is_dir() else load_nifti(str(path))


def _stem(path: Path) -> str:
    name = path.name
    return name[:-7] if name.lower().endswith(".nii.gz") else path.stem


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ct", required=True, type=Path, help="CT NIfTI file or DICOM folder")
    parser.add_argument("--mask", required=True, type=Path, help="binary mask NIfTI")
    parser.add_argument("--out", type=Path, help="output folder (default: <mask folder>/meshes)")
    parser.add_argument("--name", help="output file stem (default: mask file stem)")
    parser.add_argument("--smoothing", type=float, default=0.3, help="0 (none) .. 1 (strong)")
    parser.add_argument("--decimate", type=float, default=0.0, help="fraction of triangles to remove")
    parser.add_argument("--all-components", action="store_true",
                        help="keep every piece instead of only the largest")
    args = parser.parse_args(argv)

    ct = _load(args.ct)
    mask = load_nifti(str(args.mask))
    out = args.out or args.mask.parent / "meshes"
    name = args.name or _stem(args.mask)

    options = SurfaceOptions(smoothing_factor=args.smoothing,
                             keep_largest=not args.all_components,
                             decimation=args.decimate)
    report, paths = export_mask_mesh(mask, ct, out, name, options=options)

    print(report.summary())
    for path in paths.values():
        print(f"Saved {path}")
    print(f"Report {out / (name + '_mesh_report.json')}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
