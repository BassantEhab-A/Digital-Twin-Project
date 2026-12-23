"""Cut assessment on a box-shaped liver whose answers can be worked out by hand.

Liver: x -40..40, y -24..24, z -24..24 mm. Segment V for x < 0, VIII for x > 0.
Portal tree: root (0, 0, -40) -> bifurcation (0, 0, -14) -> tips (-34, 0, 0), (34, 0, 0).
Hepatic trees: two separate veins, from roots (-10, 0, 40), (10, 0, 40) to x = -34, 34.
All branches are horizontal beyond |x| = 20, so there the nearest-branch border
of a cut at x is the plane x itself.
"""
import dataclasses
import os

import numpy as np
import pytest

from src.core.case_manager import CaseManager
from src.core.medical_volume import MedicalVolume
from src.io.nifti_io import save_nifti
from src.resection_module import CutPlane, CutThresholds, CutContext, assess_cut
from src.vascular_module import load_graph, save_graph
from tests.test_couinaud import CT, HALF, _box, _graph, _like, _segments

PORTAL = [[(0, 0, -40), (0, 0, -14)], [(0, 0, -14), (-20, 0, 0), (-34, 0, 0)],
          [(0, 0, -14), (20, 0, 0), (34, 0, 0)]]
VEINS = [[(-10, 0, 40), (-10, 0, 20), (-20, 0, 10), (-34, 0, 10)],
         [(10, 0, 40), (10, 0, 20), (20, 0, 10), (34, 0, 10)]]
LIVER_ML = 8 * HALF.prod() / 1000
# the corners of the box are farther from the vessels than liver tissue would be
LIMITS = CutThresholds(max_vessel_distance_mm=80.0)
BY_TISSUE = dataclasses.replace(LIMITS, major_cut_always_critical=False)


def _portal(diameter=4.0):
    return _graph("portal", PORTAL, [None, 0, 0], diameter)


def _hepatic(diameter=4.0):
    return _graph("hepatic", VEINS, None, diameter)


def _context(portal=None, hepatic=None, **kwargs):
    segments, _, liver = _segments()
    return CutContext(liver, {"portal": portal or _portal(), "hepatic": hepatic or _hepatic()},
                      kwargs.pop("segments", segments), **kwargs)


def _plane(x, normal=(1, 0, 0)):
    """Removes everything beyond x, on the side of the normal."""
    return CutPlane.make((x, 0, 0), normal)


def _mask(context, inside):
    _, x, y, z = _box()
    return _like(context.liver_volume, context.liver & inside(x, y, z))


def test_plane_and_mask_of_the_same_cut_agree():
    context = _context()
    fast = assess_cut(context, _plane(12), LIMITS)
    final = assess_cut(context, _mask(context, lambda x, y, z: x > 12), LIMITS)
    assert fast.stage.startswith("preview") and final.stage == "validated masks"
    fast.stage = final.stage
    assert fast.to_dict() == final.to_dict()


def test_a_cut_that_removes_nothing_affects_nothing():
    result = assess_cut(_context(), _plane(90), CutThresholds())
    assert result.level == "EXPECTED" and not result.crossed and not result.reasons
    assert result.volumes["remnant_keeping_both_ml"] == result.volumes["functional_liver_ml"]
    assert "The cut removes no liver tissue." in result.notes


def test_cut_near_the_tips_affects_the_removed_part_only():
    result = assess_cut(_context(), _plane(30), LIMITS)
    assert result.level == "EXPECTED" and result.data_complete and not result.reasons
    assert [(c["tree"], c["edge"]) for c in result.crossed] == [("portal", "e2"), ("hepatic", "e1")]
    portal = result.crossed[0]
    assert portal["position_lps"][0] == pytest.approx(30, abs=0.5)
    assert portal["position_lps"][2] == pytest.approx(0, abs=0.5)
    assert portal["mean_diameter_mm"] == 4.0 and portal["segment_at_cut"] == "VIII"
    v = result.volumes
    assert v["remnant_ml"] == pytest.approx(LIVER_ML * 70 / 80, rel=0.02)
    assert v["remnant_keeping_both_ml"] == pytest.approx(v["remnant_ml"], rel=0.01)


def test_remnant_beyond_the_cut_loses_inflow():
    """A slab x 22..27 is removed: the tissue at x > 27 is left without its branch."""
    context = _context()
    result = assess_cut(context, _mask(context, lambda x, y, z: (x > 22) & (x < 27)), LIMITS)
    portal, hepatic = result.trees["portal"], result.trees["hepatic"]
    assert result.level == portal["level"] == "CRITICAL"
    beyond = LIVER_ML * 13 / 80
    assert portal["remnant_affected_ml"] == pytest.approx(beyond, rel=0.05)
    row = next(c for c in result.crossed if c["tree"] == "portal")
    assert row["edge"] == "e2" and row["crossings"] == 2
    assert row["remnant_affected_ml"] == portal["remnant_affected_ml"]
    assert row["remnant_affected_by_segment_ml"]["VIII"] == pytest.approx(
        portal["remnant_affected_ml"], rel=0.05)
    assert hepatic["remnant_affected_ml"] == pytest.approx(beyond, rel=0.05)
    v = result.volumes
    assert v["remnant_keeping_both_ml"] <= min(v["remnant_keeping_inflow_ml"],
                                               v["remnant_keeping_outflow_ml"])
    assert v["remnant_keeping_inflow_ml"] == pytest.approx(
        v["remnant_ml"] - portal["remnant_affected_ml"], abs=0.02)


def test_outflow_lost_although_inflow_is_kept():
    """Only the top above the right vein root is removed: portal side untouched."""
    context = _context()
    cut = _mask(context, lambda x, y, z: (z > 14) & (x > 2) & (x < 20))
    result = assess_cut(context, cut, LIMITS)
    assert result.trees["portal"]["level"] == "EXPECTED"
    assert result.trees["portal"]["crossed_edges"] == 0
    assert result.trees["hepatic"]["level"] == "CRITICAL" == result.level
    v = result.volumes
    assert v["remnant_keeping_inflow_ml"] == v["remnant_ml"]
    assert v["remnant_keeping_both_ml"] == v["remnant_keeping_outflow_ml"] < 0.6 * v["remnant_ml"]


def test_trunk_cut_is_critical():
    context = _context()
    result = assess_cut(context, _mask(context, lambda x, y, z: z < -18), BY_TISSUE)
    row = next(c for c in result.crossed if c["tree"] == "portal")
    assert row["role"] == "trunk" and row["level"] == "CRITICAL"
    assert row["liver_depending_percent"] == pytest.approx(100, abs=0.1)
    assert result.volumes["remnant_keeping_both_ml"] == 0


def test_removed_root_is_critical():
    veins = _graph("hepatic", [[(-20, 0, 20), (-34, 0, 0)], [(20, 0, 20), (34, 0, 0)]], None, 4.0)
    context = _context(hepatic=veins)
    result = assess_cut(context, _mask(context, lambda x, y, z: (z > 10) & (x > 10)), LIMITS)
    row = next(c for c in result.crossed if c["tree"] == "hepatic")
    assert row["root_removed"] and row["level"] == "CRITICAL"
    assert result.trees["hepatic"]["roots_removed"] == 1


def test_major_branch_cut_follows_the_setting():
    """Hemihepatectomy: the right branch is cut, only removed tissue depends on it."""
    context = _context(_portal(8.0), _hepatic(8.0))
    strict = assess_cut(context, _plane(2), CutThresholds(major_cut_always_critical=True))
    assert strict.level == "CRITICAL" and "major branch cut" in " ".join(strict.reasons)
    tissue = assess_cut(context, _plane(2), BY_TISSUE)
    assert not any("major branch cut" in r for r in tissue.reasons)
    assert tissue.trees["portal"]["remnant_affected_percent"] < 10


def test_small_territory_is_a_warning_and_limits_are_used():
    context = _context()
    cut = _mask(context, lambda x, y, z: (x > 27) & (x < 30))
    percent = assess_cut(context, cut, LIMITS).trees["portal"]["remnant_affected_percent"]
    assert 10 < percent < 25
    levels = [assess_cut(context, cut, dataclasses.replace(
        BY_TISSUE, warning_affected_percent=w, critical_affected_percent=c)).trees["portal"]["level"]
        for w, c in ((1, 99), (50, 99), (1, 10))]
    assert levels == ["WARNING", "EXPECTED", "CRITICAL"]


def test_cut_close_to_a_major_vessel_is_a_warning_with_the_right_distance():
    context = _context(hepatic=_hepatic(4.0), portal=_portal(6.0))
    # cap above the left / right portal branches, whose wall reaches z = 0 + 3 mm
    result = assess_cut(context, _mask(context, lambda x, y, z: (z > 6.8) & (abs(x) > 12)),
                        BY_TISSUE)
    close = result.trees["portal"]["close_major_vessels"]
    assert {c["edge"] for c in close} == {"e1", "e2"}
    assert close[0]["distance_mm"] == pytest.approx(6.8 - 3, abs=0.8)       # half a slice
    assert result.trees["portal"]["level"] == "WARNING"
    away = assess_cut(context, _mask(context, lambda x, y, z: z > 18), BY_TISSUE)
    assert not away.trees["portal"]["close_major_vessels"]


# ---------------------------------------------------------------- missing data
def test_missing_graph_is_unknown_never_expected():
    segments, _, liver = _segments()
    context = CutContext(liver, {"portal": _portal()}, segments,
                         missing={"hepatic": "No hepatic vein mask."})
    result = assess_cut(context, _plane(30), LIMITS)
    assert result.level == "UNKNOWN" and not result.data_complete
    assert result.trees["portal"]["level"] == "EXPECTED"
    assert any("No hepatic vein mask" in r for r in result.reasons)
    assert result.volumes["remnant_keeping_both_ml"] is None
    assert result.volumes["remnant_keeping_outflow_ml"] is None
    nothing = assess_cut(CutContext(liver, {}), _plane(30), LIMITS)
    assert nothing.level == "UNKNOWN" and nothing.volumes["remnant_ml"] > 0
    # a known danger is not hidden by the missing tree
    cut = _mask(context, lambda x, y, z: z < -18)
    assert assess_cut(context, cut, LIMITS).level == "CRITICAL"


@pytest.mark.parametrize("x, level", [(30, "UNKNOWN"), (-30, "EXPECTED")])
def test_gap_in_the_graph_matters_only_near_the_cut(x, level):
    portal = _portal()
    portal.disconnected = [dict(voxels=99, volume_ml=0.2, gap_mm=4.0,
                                nearest_point_lps=[27.0, 6, 0], rooted_point_lps=[27.0, 2, 0])]
    side = (1, 0, 0) if x > 0 else (-1, 0, 0)
    result = assess_cut(_context(portal), _plane(x, side), LIMITS)
    assert result.trees["portal"]["level"] == level
    assert result.trees["portal"]["data_complete"] == (level == "EXPECTED")
    portal.disconnected[0]["volume_ml"] = 0.01                       # noise
    assert assess_cut(_context(portal), _plane(x, side), LIMITS).level == "EXPECTED"


def test_opened_loop_near_the_cut_is_unknown():
    portal = _portal()
    portal.loops_broken = [dict(point_lps=[28.0, 0, 0], diameter_mm=2.0, loop_length_mm=30.0)]
    assert assess_cut(_context(portal), _plane(30), LIMITS).level == "UNKNOWN"


def test_tissue_far_from_every_vessel_is_unknown_only_along_the_cut():
    from_defaults = CutThresholds()
    short = _graph("portal", [[(-39, 0, 0), (-30, 0, 0)]], None, 4.0)
    context = _context(short)
    assert assess_cut(context, _plane(-38, (-1, 0, 0)), from_defaults
                      ).trees["portal"]["data_complete"]
    result = assess_cut(context, _plane(38), from_defaults)
    assert result.trees["portal"]["level"] == "UNKNOWN"
    assert result.trees["portal"]["remnant_far_from_vessels_ml"] > 0.3 * LIVER_ML


# ---------------------------------------------------------------- volumes, inputs
def test_volumes_match_the_flr_and_leave_out_the_tumour():
    _, _, liver = _segments()
    _, x, y, z = _box()
    tumor = _like(liver, np.hypot(np.hypot(x + 20, y), z) < 8)
    result = assess_cut(_context(tumor=tumor), _plane(10), LIMITS)
    voxel = np.prod(CT) / 1000
    healthy = (liver.voxel_data > 0) & ~(tumor.voxel_data > 0)
    assert result.volumes["functional_liver_ml"] == pytest.approx(healthy.sum() * voxel, abs=0.01)
    assert result.volumes["remnant_ml"] == pytest.approx((healthy & (x <= 10)).sum() * voxel,
                                                         abs=0.01)


def test_lumen_left_out_of_the_liver_mask_is_still_cut():
    """Liver mask with holes where the veins are: the crossing must not be missed."""
    volume, x, y, z = _box()
    liver = (abs(x) < HALF[0]) & (abs(y) < HALF[1]) & (abs(z) < HALF[2])
    hole = (np.hypot(y, z - 0) < 3) & (x > 21) & (x < 36)
    context = CutContext(_like(volume, liver & ~hole), {"portal": _portal(), "hepatic": _hepatic()})
    result = assess_cut(context, _plane(27), LIMITS)
    assert [c["edge"] for c in result.crossed if c["tree"] == "portal"] == ["e2"]
    assert result.crossed[0]["position_lps"][0] == pytest.approx(27, abs=2)


def test_remnant_volumes_of_nested_cuts_are_not_counted_twice():
    context = _context()
    cut = _mask(context, lambda x, y, z: ((z < -18) | ((x > 21) & (x < 25))))
    result = assess_cut(context, cut, LIMITS)
    rows = [c for c in result.crossed if c["tree"] == "portal"]
    assert [r["already_cut_off"] for r in rows] == [False, True]
    assert rows[1]["remnant_affected_ml"] == 0
    assert sum(r["remnant_affected_ml"] for r in rows) == pytest.approx(
        result.volumes["remnant_ml"], abs=0.02)


def test_wrong_masks_are_refused():
    context = _context()
    with pytest.raises(ValueError, match="grid"):
        assess_cut(context, _segments((0.7, 0.7, 3.0))[2], LIMITS)
    outside = _like(context.liver_volume, np.ones(context.liver.shape))
    with pytest.raises(ValueError, match="outside"):
        assess_cut(context, outside, LIMITS)


def test_thresholds_are_labelled_and_reported():
    result = assess_cut(_context(), _plane(30), LIMITS).to_dict()
    assert result["thresholds"]["notice"].startswith("UNVALIDATED ENGINEERING DEFAULTS")
    assert "critical_affected_percent" in result["thresholds"]
    assert result["thresholds"]["not_reviewed"] == ["trunk_share_percent", "ignored_piece_ml"]
    assert result["thresholds"]["major_cut_always_critical"] is False
    assert "GEOMETRIC APPROXIMATION" in result["territory_method"]


def test_case_manager_refuses_missing_and_outdated_graphs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, masks, liver = _segments()
    manager = CaseManager()
    manager.set_nifti_case(tmp_path / "patient.nii.gz", MedicalVolume(
        liver.voxel_data.astype(np.int16), liver.spacing, liver.origin, liver.direction))
    folder = manager.get_results_directory()
    save_nifti(liver, str(folder / "portal_vein.nii.gz"))
    graphs, missing = manager.get_vascular_graphs()
    assert not graphs and "build_vascular_graphs" in missing["portal"]
    path = save_graph(_portal(), folder / "vascular" / "portal_graph.json")
    os.utime(folder / "portal_vein.nii.gz", (1e9, 1e9))
    graphs, missing = manager.get_vascular_graphs()
    assert graphs == {"portal": load_graph(path)} and "hepatic" in missing
    os.utime(path, (9e8, 9e8))                                    # mask re-imported since
    graphs, missing = manager.get_vascular_graphs()
    assert not graphs and "older" in missing["portal"]
    assert manager.get_segment_map() is None
    save_nifti(masks[5], str(folder / "liver_segment_5.nii.gz"))
    assert set(np.unique(manager.get_segment_map().labels)) == {0, 5}
