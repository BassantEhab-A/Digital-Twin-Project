"""Read the expert masks of one 3D-IRCADb-01 case and check their geometry.

Layout (each folder may be nested in a folder of the same name):
    3Dircadb1.N/PATIENT_DICOM/...      the CT
    3Dircadb1.N/MASKS_DICOM/<name>/... one DICOM series per structure

The dataset is only ever read.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from src.core.geometry import geometry_differences
from src.core.medical_volume import MedicalVolume
from src.io.dicom_io import load_dicom

LIVER_NAMES = ("liver",)
PORTAL_NAMES = ("portalvein", "portalvein1")       # case 10 uses 'portalvein1'
# Eight cases have no 'venoussystem'; their 'venacava' also holds the hepatic veins.
VENOUS_NAMES = ("venoussystem", "venacava")


class GeometryMismatch(ValueError):
    """A mask does not lie on the voxel grid of its CT."""


def _child(folder: Path, name: str):
    return next((p for p in sorted(folder.iterdir())
                 if p.is_dir() and p.name.lower() == name.lower()), None)


def find_dataset_folder(case_dir, name: str) -> Path:
    """<case>/<name>, or <case>/<name>/<name> when the folder is nested."""
    folder = _child(Path(case_dir), name)
    if folder is None:
        raise FileNotFoundError(f"No {name} folder in {case_dir}")
    return _child(folder, name) or folder


def find_mask(masks_dir, names):
    """Folder of the first mask present under one of these names, else None."""
    for name in names:
        folder = _child(Path(masks_dir), name)
        if folder is not None and any(os.scandir(folder)):
            return folder
    return None


def load_mask(folder, ct: MedicalVolume) -> MedicalVolume:
    """Load one mask as 0/1 on the CT grid; raise GeometryMismatch otherwise."""
    mask = load_dicom(str(folder))
    differences = geometry_differences(mask, ct, mm=1e-3, direction=1e-3)
    if differences:
        raise GeometryMismatch(f"Mask '{Path(folder).name}' does not match PATIENT_DICOM:\n  "
                               + "\n  ".join(differences))
    # Some masks are stored as 0/1, others as 0/255, a few mix both.
    return MedicalVolume((mask.voxel_data > 0).astype(np.uint8),
                         ct.spacing, ct.origin, ct.direction)
