"""Which patient does this data belong to?

Two separate questions, answered separately:

* case_name()       - a readable folder name. Not guaranteed to be unique.
* ct_fingerprint()  - identifies the CT itself. Two different scans never
                      share a fingerprint, whatever their folders are called.

resolve_case_directory() combines them: results are reused only from a folder
whose recorded fingerprint equals that of the CT that is loaded now.
Pure Python + numpy: no Qt.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

CASE_RECORD = "case.json"

# Folder names that say what is inside, not who it belongs to. IRCADb nests
# them: 3Dircadb1.1/PATIENT_DICOM/PATIENT_DICOM/image_0
GENERIC_FOLDERS = {"patient_dicom", "dicom"}


def case_name(source_path, source_type) -> str:
    """Readable name of a case, e.g. '3Dircadb1.1'."""
    path = Path(source_path).absolute()
    if source_type == "nifti":
        # Path.stem would leave '.nii' on '.nii.gz'.
        return path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.stem
    if source_type == "dicom":
        for folder in (path, *path.parents):
            if folder.name and folder.name.lower() not in GENERIC_FOLDERS:
                return folder.name
        return path.name or "case"          # only generic names up to the drive root
    raise RuntimeError("Unknown medical-image source type.")


def ct_fingerprint(volume) -> str:
    """SHA-256 of the voxels and their geometry."""
    voxels = np.ascontiguousarray(volume.voxel_data)
    digest = hashlib.sha256()
    digest.update(f"{voxels.shape}|{voxels.dtype.str}".encode())
    for values in (volume.spacing, volume.origin, volume.direction):
        digest.update(np.asarray(values, dtype="<f8").tobytes())
    digest.update(voxels.data)
    return digest.hexdigest()


def _recorded_fingerprint(folder: Path):
    """Fingerprint stored in a results folder; None if absent or unreadable."""
    try:
        record = json.loads((folder / CASE_RECORD).read_text(encoding="utf-8"))
        return record["ct_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _is_unused(folder: Path) -> bool:
    return not folder.exists() or (folder.is_dir() and not any(folder.iterdir()))


def resolve_case_directory(root, name: str, fingerprint: str) -> Path:
    """The results folder that belongs to this CT; created if needed.

    <root>/<name> is used if it is new, empty, or recorded for this same CT.
    Otherwise it belongs to another scan, or predates case.json so its owner
    is unknown. It is then left untouched and <root>/<name>__<fingerprint>
    is used instead.
    """
    root = Path(root)
    for folder in (root / name, root / f"{name}__{fingerprint[:12]}"):
        if _is_unused(folder):
            folder.mkdir(parents=True, exist_ok=True)
            record = {"case_name": name, "ct_sha256": fingerprint}
            (folder / CASE_RECORD).write_text(json.dumps(record, indent=2),
                                              encoding="utf-8")
            return folder
        if _recorded_fingerprint(folder) == fingerprint:
            return folder
    raise RuntimeError(
        f"Neither results folder for '{name}' can be verified as belonging to "
        f"the loaded CT. Check {folder / CASE_RECORD}."
    )
