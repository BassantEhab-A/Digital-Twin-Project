"""Expert mask import: loader, geometry checks, IVC separation, registry."""
import json

import numpy as np
import pytest
import SimpleITK as sitk

from scripts.import_ircadb_masks import import_case, main
from src.core.case_manager import CaseManager
from src.core.geometry import geometry_differences
from src.core.medical_volume import MedicalVolume
from src.core.structures import GROUPS, STRUCTURE_BY_KEY, missing_runs, plan_runs
from src.io.dicom_io import load_dicom
from src.io.ircadb_masks import GeometryMismatch
from src.io.nifti_io import load_nifti
from src.resection_module import analyze_vessels, select_vessels
from src.segmentation_module.venous_split import split_venous_system

SPACING = (2.0, 2.0, 2.0)
ORIGIN = (-60.0, -50.0, 30.0)
SHAPE = (50, 60, 80)                # Z, Y, X


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    (tmp_path / "project").mkdir()
    monkeypatch.chdir(tmp_path / "project")


def _tube(points, radius):
    """Voxels within `radius` voxels of a polyline given as (z, y, x)."""
    grid = np.stack(np.mgrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]], axis=-1).astype(float)
    out = np.zeros(SHAPE, bool)
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.array(a, float), np.array(b, float)
        t = np.clip((grid - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        out |= np.linalg.norm(grid - a - t[..., None] * (b - a), axis=-1) <= radius
    return out


@pytest.fixture(scope="module")
def anatomy():
    """Vertical IVC, two hepatic veins joining near the top, one renal vein."""
    ivc = _tube([(-5, 40, 40), (55, 40, 40)], 5)
    right = _tube([(40, 40, 40), (25, 30, 12)], 2)
    left = _tube([(42, 40, 40), (30, 20, 66)], 2)
    renal = _tube([(8, 40, 40), (8, 46, 70)], 2.5)
    z, y, x = np.mgrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]]
    liver = (z >= 18) & (z <= 46) & (y >= 10) & (y <= 44) & (x >= 5) & (x <= 74)
    liver &= ~_tube([(-5, 40, 40), (55, 40, 40)], 6)
    portal = _tube([(20, 14, 20), (20, 14, 60)], 2)
    return dict(ivc=ivc, hepatic=(right | left) & ~ivc, renal=renal & ~ivc,
                venous=ivc | right | left | renal, liver=liver, portal=portal)


def _volume(mask, spacing=SPACING, origin=ORIGIN, direction=(1, 0, 0, 0, 1, 0, 0, 0, 1)):
    return MedicalVolume(mask.astype(np.uint8), spacing, origin, direction)


def _dice(a, b):
    return 2.0 * (a & b).sum() / (a.sum() + b.sum())


def _write(folder, data, spacing=SPACING, origin=ORIGIN):
    folder.mkdir(parents=True)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    uid = f"1.2.3.{abs(hash(str(folder))) % 10 ** 9}"
    for z in range(data.shape[0]):
        image = sitk.GetImageFromArray(data[z:z + 1])
        image.SetSpacing(spacing)
        for tag, text in {"0008|0060": "CT", "0020|000e": uid, "0020|000d": uid + ".1",
                          "0020|0013": str(z), "0008|0018": f"{uid}.2.{z}",
                          "0020|0032": f"{origin[0]}\\{origin[1]}\\{origin[2] + z * spacing[2]}",
                          "0020|0037": "1\\0\\0\\0\\1\\0"}.items():
            image.SetMetaData(tag, text)
        writer.SetFileName(str(folder / f"image_{z}.dcm"))
        writer.Execute(image)


def _dataset(root, masks, name="3Dircadb1.1", scale=255, **geometry):
    case = root / "data" / name
    ct = np.random.default_rng(0).integers(-100, 200, SHAPE).astype(np.int16)
    _write(case / "PATIENT_DICOM" / "PATIENT_DICOM", ct)
    _write(case / "LABELLED_DICOM" / "LABELLED_DICOM", np.full(SHAPE, 7, np.int16))
    for key, mask in masks.items():
        _write(case / "MASKS_DICOM" / "MASKS_DICOM" / key, mask.astype(np.uint8) * scale,
               **geometry)
    return case


def _snapshot(folder):
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


# -------------------------------------------------------------------- loader
def test_case_folder_loads_the_ct_not_the_labels(tmp_path, anatomy):
    case = _dataset(tmp_path, {"liver": anatomy["liver"]})
    expected = load_dicom(case / "PATIENT_DICOM" / "PATIENT_DICOM").voxel_data
    assert not (expected == 7).all()
    for folder in (case, case / "PATIENT_DICOM"):
        assert np.array_equal(load_dicom(folder).voxel_data, expected)


def test_folder_without_a_ct_is_refused(tmp_path, anatomy):
    case = _dataset(tmp_path, {"liver": anatomy["liver"]})
    (case / "PATIENT_DICOM").rename(case / "elsewhere")
    for path in (case / "elsewhere").rglob("*.dcm"):
        path.unlink()
    with pytest.raises(ValueError, match="No DICOM series"):
        load_dicom(case)


def test_folder_of_several_patients_is_refused(tmp_path):
    for i in (1, 2):
        _write(tmp_path / "data" / f"3Dircadb1.{i}" / "PATIENT_DICOM",
               np.zeros((3, 8, 8), np.int16))
    with pytest.raises(ValueError, match="2 patients"):
        load_dicom(tmp_path / "data")


# ------------------------------------------------------------------ registry
def test_imported_structures_never_trigger_a_model_run(tmp_path):
    runs = plan_runs(GROUPS)
    outputs = {k for run in runs for k in run.outputs}
    for key in ("portal_vein", "hepatic_vein"):
        assert STRUCTURE_BY_KEY[key].group == "vessels"
        assert key not in outputs
    assert {"liver_vessels", "portal_vein_and_splenic_vein"} <= outputs     # fallback kept
    for key in outputs:
        (tmp_path / f"{key}.nii.gz").touch()
    assert missing_runs(runs, tmp_path) == []


# ------------------------------------------------------------------ geometry
@pytest.mark.parametrize("field, change", [
    ("shape", dict(mask=np.ones((3, 4, 6), bool))),
    ("spacing", dict(spacing=(2.0, 2.0, 2.5))),
    ("origin", dict(origin=(-60.0, -50.0, 31.0))),
    ("direction", dict(direction=(-1, 0, 0, 0, 1, 0, 0, 0, 1))),
])
def test_each_geometry_difference_is_named(field, change):
    ones = np.ones((3, 4, 5), bool)
    assert geometry_differences(_volume(ones), _volume(ones)) == []
    differences = geometry_differences(_volume(ones), _volume(**{"mask": ones, **change}))
    assert len(differences) == 1 and differences[0].startswith(field)


@pytest.mark.parametrize("geometry", [dict(origin=(-60.0, -50.0, 34.0)),
                                      dict(spacing=(2.0, 2.0, 2.5))])
def test_import_stops_on_mismatch_and_writes_nothing(tmp_path, anatomy, geometry, capsys):
    case = _dataset(tmp_path, {"portalvein": anatomy["portal"]}, **geometry)
    with pytest.raises(GeometryMismatch, match="portalvein"):
        import_case(case)
    assert main([str(case)]) == 1
    assert "STOPPED" in capsys.readouterr().err
    assert not list((tmp_path / "project").rglob("*"))


# ---------------------------------------------------------------- separation
def test_ivc_hepatic_and_renal_veins_are_separated(anatomy):
    split = split_venous_system(_volume(anatomy["venous"]), _volume(anatomy["liver"]))
    ivc, hepatic, other = (v.voxel_data > 0 for v in
                           (split.ivc, split.hepatic_vein, split.other_veins))
    assert _dice(ivc, anatomy["ivc"]) > 0.95
    assert _dice(hepatic, anatomy["hepatic"]) > 0.90
    assert not (hepatic & anatomy["renal"]).any()
    # an exact partition of the original mask
    assert np.array_equal(ivc.astype(int) + hepatic + other, anatomy["venous"].astype(int))


def test_one_root_per_hepatic_vein_in_world_coordinates(anatomy):
    split = split_venous_system(_volume(anatomy["venous"]), _volume(anatomy["liver"]))
    assert len(split.roots) == 2
    axis = np.array(ORIGIN[:2]) + np.array((40, 40)) * SPACING[0]
    for root in split.roots:
        point = np.array(root["point_lps"])
        z, y, x = root["voxel_zyx"]
        assert split.hepatic_vein.voxel_data[z, y, x]
        assert np.allclose(point, np.array(ORIGIN) + np.array((x, y, z)) * SPACING)
        # The wall is 10 mm from the axis. An oblique junction is only located
        # to within about the width of the joining vein (8 mm here).
        assert 8.0 < np.linalg.norm(point[:2] - axis) < 18.0
    assert sorted(np.sign(r["point_lps"][0] - axis[0]) for r in split.roots) == [-1, 1]


def test_split_refuses_a_mask_without_hepatic_veins(anatomy):
    with pytest.raises(ValueError, match="No hepatic vein"):
        split_venous_system(_volume(anatomy["ivc"]), _volume(anatomy["liver"]))
    with pytest.raises(ValueError, match="empty"):
        split_venous_system(_volume(anatomy["ivc"] & False), _volume(anatomy["liver"]))


# -------------------------------------------------------------------- import
@pytest.mark.parametrize("scale", [1, 255])
def test_import_end_to_end(tmp_path, anatomy, scale):
    case = _dataset(tmp_path, {"liver": anatomy["liver"], "portalvein": anatomy["portal"],
                               "venoussystem": anatomy["venous"]}, scale=scale)
    before = _snapshot(case)
    report = import_case(case)
    assert _snapshot(case) == before                        # dataset untouched
    assert report["case"] == "3Dircadb1.1"
    assert report["hepatic_outflow"]["status"] == "AVAILABLE"
    assert len(report["hepatic_roots"]) == 2

    # the application finds them for the same CT, whichever folder was selected
    manager = CaseManager()
    manager.set_dicom_case(case, load_dicom(case))
    masks = manager.get_existing_masks()
    assert set(masks) == {"portal_vein", "hepatic_vein"}
    assert set(np.unique(masks["portal_vein"].voxel_data)) == {0, 1}
    assert np.array_equal(masks["portal_vein"].voxel_data > 0, anatomy["portal"])
    saved = manager.get_results_directory() / "expert_import"
    assert json.loads((saved / "import_report.json").read_text()) == report
    assert _dice(load_nifti(str(saved / "ivc.nii.gz")).voxel_data > 0, anatomy["ivc"]) > 0.95


def test_missing_venous_mask_means_unknown_not_absent(tmp_path, anatomy):
    case = _dataset(tmp_path, {"liver": anatomy["liver"], "portalvein1": anatomy["portal"]})
    report = import_case(case)
    assert report["source_masks"]["portal"] == "portalvein1"
    assert report["portal_inflow"]["status"] == "AVAILABLE"
    assert report["hepatic_outflow"]["status"] == "UNKNOWN"
    results = tmp_path / "project" / "results" / "3Dircadb1.1"
    assert (results / "portal_vein.nii.gz").exists()
    assert not (results / "hepatic_vein.nii.gz").exists()


def test_venacava_is_used_when_there_is_no_venoussystem(tmp_path, anatomy):
    case = _dataset(tmp_path, {"liver": anatomy["liver"], "venacava": anatomy["venous"]})
    report = import_case(case)
    assert report["source_masks"]["venous"] == "venacava"
    assert report["hepatic_outflow"]["status"] == "AVAILABLE"
    assert report["portal_inflow"]["status"] == "UNKNOWN"


def test_trace_ends_where_the_drawn_ivc_ends(anatomy):
    """Below the end of the IVC a hepatic branch must not be taken for the IVC."""
    ivc = anatomy["ivc"].copy()
    ivc[:28] = False
    venous = ivc | anatomy["hepatic"]
    split = split_venous_system(_volume(venous), _volume(anatomy["liver"]))
    assert not (split.ivc.voxel_data > 0)[:27].any()
    assert len(split.roots) == 2


# ----------------------------------------------------------------- selection
def _masks(*keys, empty=()):
    ones = np.ones((3, 4, 5), bool)
    return {k: _volume(ones if k not in empty else ~ones) for k in (*keys, *empty)}


TS = ("liver_vessels", "portal_vein_and_splenic_vein", "inferior_vena_cava")


@pytest.mark.parametrize("masks, chosen, inflow, outflow", [
    # expert masks replace both overlapping model masks
    (_masks(*TS, "portal_vein", "hepatic_vein"),
     {"portal_vein", "hepatic_vein", "inferior_vena_cava"}, "AVAILABLE", "AVAILABLE"),
    # portal only: liver_vessels would count the portal branches again
    (_masks(*TS, "portal_vein"), {"portal_vein", "inferior_vena_cava"}, "AVAILABLE", "UNKNOWN"),
    (_masks(*TS, "portal_vein", empty=("hepatic_vein",)),
     {"portal_vein", "inferior_vena_cava"}, "AVAILABLE", "UNKNOWN"),
    # hepatic only: the model's portal trunk is still a valid fallback
    (_masks(*TS, "hepatic_vein"),
     {"hepatic_vein", "portal_vein_and_splenic_vein", "inferior_vena_cava"},
     "AVAILABLE", "AVAILABLE"),
    # no expert mask: everything from the model, as before
    (_masks(*TS), set(TS), "AVAILABLE", "UNKNOWN"),
    ({}, set(), "UNKNOWN", "UNKNOWN"),
])
def test_selection_never_counts_a_vessel_twice(masks, chosen, inflow, outflow):
    vessels, flow = select_vessels(masks)
    assert set(vessels) == chosen
    assert flow["portal_inflow"]["status"] == inflow
    assert flow["hepatic_outflow"]["status"] == outflow
    assert all("reason" in f for f in flow.values() if f["status"] == "UNKNOWN")


def test_import_reason_is_passed_on():
    report = {"hepatic_outflow": {"status": "UNKNOWN", "reason": "because"}}
    _, flow = select_vessels(_masks("portal_vein"), report)
    assert flow["hepatic_outflow"]["reason"] == "because"


# --------------------------------------------------------------- drainage
def test_drainage_is_judged_from_the_hepatic_roots(anatomy):
    split = split_venous_system(_volume(anatomy["venous"]), _volume(anatomy["liver"]))
    veins, liver = split.hepatic_vein.voxel_data > 0, anatomy["liver"]
    x = np.mgrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]][2]
    roots = {"hepatic_vein": split.root_labels}

    def analyse(removed):
        out = analyze_vessels(_volume(removed), _volume(liver & ~removed),
                              {"hepatic_vein": split.hepatic_vein}, roots=roots)
        return out["vessels"]["hepatic_vein"]

    # nothing removed: two separate trees, both draining
    none = analyse(liver & False)
    assert (none["roots_remaining"], none["roots_total"]) == (2, 2)
    assert none["newly_disconnected_ml"] == 0.0

    # a slab through one vein: its peripheral part loses its outlet
    slab = analyse(liver & (x >= 20) & (x < 24))
    assert slab["roots_remaining"] == 2
    assert slab["newly_disconnected_ml"] == pytest.approx(
        (veins & (x < 20)).sum() * 8.0 / 1000.0, rel=0.02)

    # the whole of that side removed: that vein is gone, the other still drains
    side = analyse(liver & (x < 40))
    assert side["newly_disconnected_ml"] == pytest.approx(0.0, abs=0.02)


def test_application_reads_roots_back(tmp_path, anatomy):
    case = _dataset(tmp_path, {"liver": anatomy["liver"], "portalvein": anatomy["portal"],
                               "venoussystem": anatomy["venous"]})
    manager = CaseManager()
    manager.set_dicom_case(case, load_dicom(case))
    assert manager.get_expert_import() == (None, None)
    written = import_case(case)
    report, roots = manager.get_expert_import()
    assert report == written
    assert set(np.unique(roots.voxel_data)) == {0, 1, 2}
    for number, root in enumerate(report["hepatic_roots"], start=1):
        assert roots.voxel_data[tuple(root["voxel_zyx"])] == number
