"""Expert / automatic comparison on trees whose answers can be worked out by hand."""
import csv

import numpy as np
import pytest

import scripts.evaluate_vessels as evaluation
from src.vascular_module.compare import centreline_in_mask, compare_graphs
from tests.test_couinaud import _box, _graph, _like, _segments
from tests.test_cut_assessment import PORTAL, _portal

LIVER = _segments()[2]
RIGHT_ONLY = [PORTAL[0], PORTAL[2]]          # the branch towards x < 0 is missing


def test_a_graph_agrees_with_itself():
    found = compare_graphs(_portal(), _portal(), LIVER)
    assert found["completeness_percent"] == 100 and found["extra_percent"] == 0
    assert found["diameter_error_abs_mean_mm"] == 0 and found["diameter_edges"] > 0
    assert found["expert_length_mm"] == found["automatic_length_mm"] > 80


def test_missing_branch_lowers_completeness_and_is_extra_the_other_way():
    whole, part = _portal(), _graph("portal", RIGHT_ONLY, [None, 0], 4.0)
    found = compare_graphs(whole, part, LIVER)
    expected = 100 * found["automatic_length_mm"] / found["expert_length_mm"]
    # the missing branch is still within 3 mm of its sibling next to the junction
    assert expected <= found["completeness_percent"] < expected + 6
    assert found["extra_percent"] == 0
    back = compare_graphs(part, whole, LIVER)
    assert back["completeness_percent"] == 100
    assert back["extra_percent"] == pytest.approx(100 - found["completeness_percent"], abs=0.2)


def test_diameter_error_is_signed_automatic_minus_expert():
    found = compare_graphs(_portal(4.0), _portal(5.5), LIVER)
    assert found["diameter_error_mean_mm"] == found["diameter_error_median_mm"] == 1.5
    assert compare_graphs(_portal(5.5), _portal(4.0), LIVER)["diameter_error_mean_mm"] == -1.5


def test_vessel_moved_too_far_is_not_matched():
    def moved(dy):
        return _graph("portal", [[(x, y + dy, z) for x, y, z in line] for line in PORTAL],
                      [None, 0, 0], 4.0)
    assert compare_graphs(_portal(), moved(2.5), LIVER)["completeness_percent"] == 100
    far = compare_graphs(_portal(), moved(3.5), LIVER)
    assert far["completeness_percent"] == 0 and far["extra_percent"] == 100
    assert far["diameter_edges"] == 0 and far["diameter_error_mean_mm"] is None


def test_centreline_in_a_mask_of_both_systems():
    _, x, y, z = _box()
    share = centreline_in_mask(_portal(), _like(LIVER, x > 1), LIVER)
    # right branch 24.4 + 14 mm of 86.8 mm; the trunk (10 mm, at x = 0) is left out
    assert share == pytest.approx(44, abs=2)


def test_cuts_remove_the_stated_share_of_the_liver():
    liver = np.asarray(LIVER.voxel_data) > 0
    _, x, y, z = _box()
    points = np.stack([x, y, z], axis=-1)[liver]
    for (name, plane), (_, direction, share) in zip(evaluation.planes(LIVER), evaluation.CUTS):
        removed = plane.signed_distance(points) > 0
        assert removed.mean() == pytest.approx(share, abs=0.04), name
        assert (points[removed] @ direction).min() > (points[~removed] @ direction).max(), name


@pytest.mark.parametrize("expert, automatic, change", [
    ("CRITICAL", "CRITICAL", "same"), ("CRITICAL", "WARNING", "lower"),
    ("EXPECTED", "WARNING", "higher"), ("WARNING", "UNKNOWN", "becomes UNKNOWN"),
    ("CRITICAL", "UNKNOWN", "becomes UNKNOWN"), ("UNKNOWN", "CRITICAL", "expert UNKNOWN")])
def test_flag_change(expert, automatic, change):
    assert evaluation.flag_change(expert, automatic) == change


def test_every_failure_is_listed_and_18_and_19_come_last(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "OUTPUT", tmp_path)

    def fake(dataset, number):
        if number == 3:
            raise RuntimeError("broken case")
        return dict(row=dict(case=number, group=evaluation.group_of(number)), cuts=[], failures=[])
    monkeypatch.setattr(evaluation, "evaluate_case", fake)
    assert evaluation.main(["unused", "--cases", "18", "3", "20"]) == 1
    with open(tmp_path / "cases.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["case"] for r in rows] == ["3", "20", "18"]
    assert [r["group"] for r in rows] == ["main", "main", "case 18 (separate)"]
    with open(tmp_path / "failures.csv", encoding="utf-8") as handle:
        failures = list(csv.DictReader(handle))
    assert [f["case"] for f in failures] == ["3"] and "broken case" in failures[0]["reason"]
