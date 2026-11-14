"""Stage 4 - volumetry, FLR and the conservation check (plan §5.3, §9)."""
import numpy as np
import pytest

from src.resection_module.cutting_plane import AXIS_NORMALS, CuttingPlane
from src.resection_module.geometry import with_voxel_data
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_volumetry import (
    conservation_problems,
    measure_resection,
    volume_cm3,
)
from synthetic import box_mask, make_volume, rotated_direction

SPACING = (1.0, 1.5, 2.0)          # X, Y, Z - deliberately anisotropic
VOXEL_MM3 = float(np.prod(SPACING))


def liver_case(shape=(10, 10, 10)):
    ct = make_volume(np.zeros(shape, dtype=np.int16), spacing=SPACING,
                     origin=(3.0, -2.0, 5.0))
    liver = with_voxel_data(ct, box_mask(shape, 0, shape[0] - 1, 0, shape[1] - 1,
                                         0, shape[2] - 1))
    return ct, ResectionEngine(ct, {"liver": liver})


# ------------------------------------------------------------------ raw volume
def test_volume_uses_voxel_count_and_physical_spacing():
    mask = np.zeros((6, 7, 8), dtype=np.uint8)
    mask[1:4, 2:5, 3:6] = 1                       # 3 x 3 x 3 = 27 voxels
    assert volume_cm3(mask, SPACING) == pytest.approx(27 * VOXEL_MM3 / 1000.0)


def test_volume_ignores_orientation_and_origin():
    """A rotated scan holds the same tissue: volume is a count, not a placement."""
    plain = make_volume(np.zeros((8, 8, 8), dtype=np.int16), spacing=SPACING)
    tilted = make_volume(np.zeros((8, 8, 8), dtype=np.int16), spacing=SPACING,
                         origin=(40.0, -12.0, 7.0),
                         direction=rotated_direction(37.0, "z"))
    box = box_mask((8, 8, 8), 2, 5, 1, 6, 0, 3)
    assert volume_cm3(box, plain.spacing) == volume_cm3(box, tilted.spacing)


def test_empty_mask_has_no_volume():
    assert volume_cm3(np.zeros((4, 4, 4), dtype=np.uint8), SPACING) == 0.0


# ------------------------------------------------------------------- FLR maths
def test_measurements_split_the_liver_in_two_numbers():
    ct, engine = liver_case()
    result = engine.plan(CuttingPlane(point=engine.liver_centre_mm,
                                      normal=AXIS_NORMALS["axial"]))
    measurements = result.measurements

    assert measurements["total_liver_cm3"] == pytest.approx(1000 * VOXEL_MM3 / 1000.0)
    # Slice centres sit at z = 6 + 2k mm; the plane is at 15 mm, so k = 5..9
    # (5 slices) fall on the specimen side of the liver centre.
    assert measurements["remaining_cm3"] == pytest.approx(500 * VOXEL_MM3 / 1000.0)
    assert measurements["resected_cm3"] == pytest.approx(500 * VOXEL_MM3 / 1000.0)
    assert measurements["flr_percent"] == pytest.approx(50.0)
    assert measurements["resected_percent"] == pytest.approx(50.0)


def test_flr_and_resected_percentages_add_up():
    ct, engine = liver_case()
    for axis in AXIS_NORMALS:
        result = engine.plan(CuttingPlane(point=engine.liver_centre_mm,
                                          normal=AXIS_NORMALS[axis]))
        m = result.measurements
        assert m["flr_percent"] + m["resected_percent"] == pytest.approx(100.0)
        assert m["remaining_cm3"] + m["resected_cm3"] == pytest.approx(
            m["total_liver_cm3"])


def test_a_cut_that_removes_everything_leaves_no_remnant():
    ct, engine = liver_case()
    plane = CuttingPlane(point=engine.liver_centre_mm, normal=(0, 0, 1))
    result = engine.plan(plane.translated(-50.0))
    assert result.measurements["flr_percent"] == pytest.approx(0.0)
    assert result.measurements["resected_percent"] == pytest.approx(100.0)


def test_measure_resection_works_on_any_result():
    """The function is pure: masks in, numbers out."""
    ct, engine = liver_case(shape=(6, 6, 6))
    result = engine.plan(CuttingPlane(point=(0.0, 0.0, 1e6), normal=(0, 0, 1)))
    assert result.resected_voxels == 0
    measurements = measure_resection(ct, engine.liver_mask.voxel_data, result)
    assert measurements["flr_percent"] == pytest.approx(100.0)
    assert measurements["total_liver_cm3"] == pytest.approx(216 * VOXEL_MM3 / 1000.0)


# ---------------------------------------------------------------- consistency
def test_conservation_holds_for_a_real_partition():
    ct, engine = liver_case()
    result = engine.plan(engine.suggest_plane(axis="sagittal", offset_mm=2.0))
    assert conservation_problems(result.measurements) == []
    assert result.warnings == []            # and the engine stayed quiet


def test_conservation_reports_a_missing_chunk():
    """If a future cut ever loses voxels, the numbers have to say so."""
    ct, engine = liver_case()
    result = engine.plan(engine.suggest_plane())
    result.remaining.voxel_data[:3] = 0     # pretend the remnant shrank
    result.measurements = measure_resection(ct, engine.liver_mask.voxel_data, result)

    problems = conservation_problems(result.measurements)
    assert len(problems) == 1
    assert "not conserved" in problems[0]


def test_conservation_tolerates_one_voxel_of_rounding():
    ct, engine = liver_case()
    result = engine.plan(engine.suggest_plane())
    measurements = measure_resection(ct, engine.liver_mask.voxel_data, result)
    one_voxel = measurements["voxel_mm3"] / 1000.0

    assert conservation_problems({**measurements,
                                  "remaining_cm3": measurements["remaining_cm3"]
                                                   - 0.99 * one_voxel}) == []
    assert conservation_problems({**measurements,
                                  "remaining_cm3": measurements["remaining_cm3"]
                                                   - 2.0 * one_voxel})


def test_the_engine_reports_overlap_between_the_halves():
    ct, engine = liver_case()
    result = engine.plan(engine.suggest_plane())
    result.resected.voxel_data |= result.remaining.voxel_data      # both halves win
    problems = result.partition_problems(engine.liver_mask.voxel_data)
    assert any("both resected and remaining" in p for p in problems)


# ------------------------------------------------------ a liver with no denominator
def test_an_empty_liver_has_no_percentages():
    """Nothing to divide by is not a percentage: the counts are the whole answer.

    An accepted plan can take the organ, and the next preview is then measured
    against an empty liver - which used to raise ZeroDivisionError inside the
    worker and show the user a failure dialog instead of a result.
    """
    ct, engine = liver_case()
    nothing = np.zeros(ct.voxel_data.shape, dtype=np.uint8)
    result = engine.plan(CuttingPlane(point=(0.0, 0.0, 1e6), normal=(0, 0, 1)))
    result.resected = with_voxel_data(ct, nothing)
    result.remaining = with_voxel_data(ct, nothing)

    measurements = measure_resection(ct, nothing, result)

    assert measurements["total_liver_cm3"] == 0.0
    assert measurements["resected_percent"] == 0.0
    assert measurements["flr_percent"] == 0.0
    assert conservation_problems(measurements) == []


def test_a_cut_after_the_organ_is_gone_says_what_happened():
    ct, engine = liver_case()
    took_everything = CuttingPlane(point=engine.liver_centre_mm,
                                   normal=(0, 0, 1)).translated(-50.0)
    engine.confirm(engine.plan(took_everything))

    result = engine.plan(CuttingPlane(point=engine.liver_centre_mm, normal=(0, 0, 1)))

    assert result.measurements["total_liver_cm3"] == 0.0
    assert result.measurements["flr_percent"] == 0.0
    assert any("left no liver" in warning for warning in result.warnings)
