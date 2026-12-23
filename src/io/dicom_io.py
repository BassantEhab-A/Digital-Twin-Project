"""
DICOM loader with recursive series discovery and metadata extraction.
"""

import logging
from pathlib import Path

import SimpleITK as sitk

from src.core.medical_volume import MedicalVolume

logger = logging.getLogger(__name__)


# 3D-IRCADb folders that hold label images and masks, never the CT itself.
NOT_A_CT = {"labelled_dicom", "masks_dicom"}


def _has_series(folder):
    return bool(sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(folder)))


def _find_series_directory(folder_path):
    """Return the directory that actually contains a DICOM series."""
    folder_path = Path(folder_path)

    if _has_series(folder_path):
        return folder_path

    subfolders = [p for p in sorted(folder_path.rglob("*"))
                  if p.is_dir()
                  and not NOT_A_CT.intersection(
                      part.lower() for part in p.relative_to(folder_path).parts)]

    # 3D-IRCADb: the CT is in PATIENT_DICOM.
    patients = [p for p in subfolders if p.name.lower() == "patient_dicom" and _has_series(p)]
    if len(patients) > 1:
        raise ValueError(
            f"{folder_path} contains {len(patients)} patients. "
            "Select the folder of one case (e.g. 3Dircadb1.1)."
        )
    if patients:
        return patients[0]
    return next((p for p in subfolders if _has_series(p)), None)


def _read_metadata(dicom_names):
    """Extract useful tags from the first DICOM slice."""
    metadata = {}
    if not dicom_names:
        return metadata

    try:
        import pydicom
        ds = pydicom.dcmread(dicom_names[0], stop_before_pixels=True)

        for tag in (
            "StudyDescription",
            "SeriesDescription",
            "PatientID",
            "PatientName",
            "Modality",
            "BodyPartExamined",
        ):
            value = getattr(ds, tag, "")
            metadata[tag] = str(value) if value is not None else ""
    except Exception as error:
        logger.warning("DICOM metadata could not be read: %s", error)

    return metadata


def load_dicom(folder_path):
    series_directory = _find_series_directory(folder_path)

    if series_directory is None:
        raise ValueError(
            f"No DICOM series found in: {folder_path}\n"
            "Make sure you selected the folder that directly contains "
            "the DICOM slice files (e.g., image_0, image_1, ...)."
        )

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(series_directory))

    if not series_ids:
        raise ValueError(
            f"SimpleITK returned no series IDs for {series_directory}"
        )

    dicom_names = reader.GetGDCMSeriesFileNames(
        str(series_directory), series_ids[0]
    )
    logger.info("Loading %d DICOM slices from %s", len(dicom_names), series_directory)

    metadata = _read_metadata(dicom_names)

    reader.SetFileNames(dicom_names)

    image = reader.Execute()

    spacing = image.GetSpacing()
    origin = image.GetOrigin()
    direction = image.GetDirection()

    voxel_data = sitk.GetArrayFromImage(image)
    logger.info("CT array (Z,Y,X) %s, %s, %.1f MB", voxel_data.shape,
                image.GetPixelIDTypeAsString(), voxel_data.nbytes / 1024 ** 2)

    del image

    return MedicalVolume(
        voxel_data=voxel_data,
        spacing=spacing,
        origin=origin,
        direction=direction,
        metadata=metadata,
    )
