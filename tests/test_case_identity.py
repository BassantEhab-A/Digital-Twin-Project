"""Every patient gets their own results folder, and nothing crosses over."""
import json

import numpy as np
import pytest
import SimpleITK as sitk

from src.core.case_identity import CASE_RECORD, case_name, ct_fingerprint
from src.core.case_manager import CaseManager
from src.core.medical_volume import MedicalVolume
from src.io.dicom_io import load_dicom
from src.io.nifti_io import load_nifti, save_nifti

IDENTITY = tuple(np.eye(3).ravel())


def _ct(value, spacing=(1.0, 1.0, 1.0)):
    """Same shape and geometry for every value: only the voxels differ."""
    return MedicalVolume(np.full((4, 5, 6), value, np.int16), spacing, (0.0, 0.0, 0.0), IDENTITY)


def _mask(value=1):
    return MedicalVolume(np.full((4, 5, 6), value, np.uint8), (1.0, 1.0, 1.0),
                         (0.0, 0.0, 0.0), IDENTITY)


def _load(folder, volume):
    manager = CaseManager()
    manager.set_dicom_case(folder, volume)
    return manager


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # results/ is relative to the cwd


# --------------------------------------------------------------------- names
@pytest.mark.parametrize("selected", [
    "3Dircadb1.7",
    "3Dircadb1.7/PATIENT_DICOM",
    "3Dircadb1.7/PATIENT_DICOM/PATIENT_DICOM",      # layout of the extracted dataset
    "3Dircadb1.7/patient_dicom",
])
def test_ircadb_name_is_the_same_at_every_level(tmp_path, selected):
    assert case_name(tmp_path / "data" / selected, "dicom") == "3Dircadb1.7"


def test_twenty_ircadb_cases_get_twenty_names(tmp_path):
    names = {case_name(tmp_path / f"3Dircadb1.{i}" / "PATIENT_DICOM" / "PATIENT_DICOM", "dicom")
             for i in range(1, 21)}
    assert len(names) == 20


@pytest.mark.parametrize("path, kind, expected", [
    ("scans/john", "dicom", "john"),
    ("scans/ct.v2.nii.gz", "nifti", "ct.v2"),
    ("scans/ct.nii", "nifti", "ct"),
    ("/PATIENT_DICOM", "dicom", "PATIENT_DICOM"),   # nothing better to use
])
def test_other_sources_keep_their_name(path, kind, expected):
    assert case_name(path, kind) == expected


# --------------------------------------------------------------- fingerprint
def test_fingerprint_depends_on_voxels_and_geometry():
    assert ct_fingerprint(_ct(1)) == ct_fingerprint(_ct(1))
    assert ct_fingerprint(_ct(1)) != ct_fingerprint(_ct(2))
    assert ct_fingerprint(_ct(1)) != ct_fingerprint(_ct(1, spacing=(1.0, 1.0, 2.0)))


# ----------------------------------------------------------------- isolation
def test_converted_ct_is_not_shared_between_ircadb_cases():
    a = _load("3Dircadb1.1/PATIENT_DICOM/PATIENT_DICOM", _ct(10))
    b = _load("3Dircadb1.2/PATIENT_DICOM/PATIENT_DICOM", _ct(20))
    path_a, path_b = a.prepare_segmentation_input(), b.prepare_segmentation_input()
    assert path_a != path_b
    assert (load_nifti(str(path_a)).voxel_data == 10).all()
    assert (load_nifti(str(path_b)).voxel_data == 20).all()


def test_same_name_different_patient_is_kept_apart():
    """Same folder name, same grid: only the fingerprint can tell them apart."""
    a = _load("hospital_a/scan/DICOM", _ct(10))
    save_nifti(_mask(), str(a.get_mask_path("liver")))
    a.prepare_segmentation_input()

    b = _load("hospital_b/scan/DICOM", _ct(20))
    assert b.case_name == a.case_name
    assert b.get_results_directory() != a.get_results_directory()
    assert b.existing_mask_keys() == []
    assert b.get_existing_masks() == {}
    assert (load_nifti(str(b.prepare_segmentation_input())).voxel_data == 20).all()


def test_reloading_the_same_case_finds_its_results():
    first = _load("3Dircadb1.1/PATIENT_DICOM", _ct(10))
    save_nifti(_mask(), str(first.get_mask_path("liver")))
    converted = first.prepare_segmentation_input()
    stamp = converted.stat().st_mtime_ns

    again = _load("3Dircadb1.1/PATIENT_DICOM/PATIENT_DICOM", _ct(10))
    assert set(again.get_existing_masks()) == {"liver"}
    assert again.prepare_segmentation_input() == converted
    assert converted.stat().st_mtime_ns == stamp            # not converted twice


def test_one_manager_switching_cases_follows_the_ct():
    manager = _load("a/scan", _ct(10))
    first = manager.get_results_directory()
    manager.set_dicom_case("b/scan", _ct(20))
    second = manager.get_results_directory()
    manager.set_dicom_case("a/scan", _ct(10))
    assert first != second
    assert manager.get_results_directory() == first


@pytest.mark.parametrize("record", [None, "", "{}", "[]", "not json"])
def test_folder_with_unknown_owner_is_neither_used_nor_touched(tmp_path, record):
    old = tmp_path / "results" / "scan"
    old.mkdir(parents=True)
    save_nifti(_mask(), str(old / "liver.nii.gz"))
    save_nifti(_ct(99), str(old / "input_scan.nii.gz"))
    if record is not None:
        (old / CASE_RECORD).write_text(record)
    before = {p.name: p.read_bytes() for p in old.iterdir()}

    manager = _load("scan", _ct(10))
    assert manager.get_results_directory().resolve() != old
    assert manager.get_existing_masks() == {}
    assert (load_nifti(str(manager.prepare_segmentation_input())).voxel_data == 10).all()
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before


def test_empty_existing_folder_is_claimed(tmp_path):
    (tmp_path / "results" / "scan").mkdir(parents=True)
    folder = _load("scan", _ct(10)).get_results_directory()
    assert folder.name == "scan"
    assert json.loads((folder / CASE_RECORD).read_text())["case_name"] == "scan"


# ------------------------------------------------------------ real DICOM I/O
def _write_series(folder, value):
    folder.mkdir(parents=True)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for z in range(3):
        image = sitk.GetImageFromArray(np.full((1, 8, 8), value + z, np.int16))
        for tag, text in {"0008|0060": "CT", "0020|000e": f"1.2.3.{value}",
                          "0020|000d": f"1.2.4.{value}", "0020|0013": str(z),
                          "0020|0032": f"0\\0\\{z}", "0020|0037": "1\\0\\0\\0\\1\\0",
                          "0008|0018": f"1.2.5.{value}.{z}"}.items():
            image.SetMetaData(tag, text)
        writer.SetFileName(str(folder / f"image_{z}.dcm"))
        writer.Execute(image)


def test_two_ircadb_style_dicom_folders_end_to_end(tmp_path):
    converted = {}
    for name, value in (("3Dircadb1.1", 100), ("3Dircadb1.2", 200)):
        source = tmp_path / "data" / name / "PATIENT_DICOM" / "PATIENT_DICOM"
        _write_series(source, value)
        manager = _load(source.parent, load_dicom(source.parent))
        converted[name] = manager.prepare_segmentation_input()
        assert converted[name].parent.name == name
        assert load_nifti(str(converted[name])).voxel_data.min() == value
    assert len(set(converted.values())) == 2
