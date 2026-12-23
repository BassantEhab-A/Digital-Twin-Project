"""Affected branches (3D highlight), their report, and the background vessel check."""
import json
import threading
import time

import numpy as np
import pytest
import vtk

from src.core.case_manager import CaseManager
from src.resection_module import (DISCLAIMER, LEVEL_COLORS, ResectionResult, assess_cut,
                                  export_resection)
from tests.test_cut_assessment import LIMITS, _context, _mask, _plane, _portal


def _slab(context):
    """Removes x 22..27: both right branches go on beyond it, without their root."""
    return assess_cut(context, _mask(context, lambda x, y, z: (x > 22) & (x < 27)), LIMITS)


def test_branch_beyond_the_cut_is_highlighted_in_the_remnant_only():
    result = _slab(_context())
    cut_off = {(b.tree, b.edge): b for b in result.affected if b.state == "cut off"}
    assert set(cut_off) == {("portal", "e2"), ("hepatic", "e1")}
    for branch in cut_off.values():
        points = np.concatenate(branch.lines)
        assert len(branch.lines) == 1 and branch.level == "CRITICAL"
        assert points[:, 0].min() == pytest.approx(27, abs=1)      # nothing removed,
        assert points[:, 0].max() == pytest.approx(34, abs=1)      # nothing still supplied
    assert result.trees["portal"]["branches_cut_off_in_remnant"] == ["e2"]


def test_removed_tip_is_not_highlighted():
    assert assess_cut(_context(), _plane(30), LIMITS).affected == []


def test_major_vessel_close_to_the_cut_is_highlighted_as_a_warning():
    context = _context(_portal(6.0))
    cut = _mask(context, lambda x, y, z: (y > 5) & (x < -5))
    result = assess_cut(context, cut, LIMITS)
    listed = {c["edge"] for c in result.trees["portal"]["close_major_vessels"]}
    close = [b for b in result.affected if b.state == "close"]
    assert listed and {b.edge for b in close} == listed
    assert {b.level for b in close} == {"WARNING"}
    assert result.trees["portal"]["branches_cut_off_in_remnant"] == []


def _result(**extra):
    empty = vtk.vtkPolyData()
    return ResectionResult(
        plane=None, retained=empty, removed=empty, retained_mesh_ml=0.0, removed_mesh_ml=0.0,
        retained_closed=True, removed_closed=True, total_ml=10.0, retained_ml=8.0,
        removed_ml=2.0, tumor_excluded=False, tumor_ml=0.0, extra=extra)


def test_report_has_the_assessment_and_the_disclaimer(tmp_path):
    export_resection(_result(cut_assessment=_slab(_context()).to_dict()), tmp_path)
    report = json.loads((tmp_path / "resection_report.json").read_text(encoding="utf-8"))
    saved = report["cut_assessment"]
    assert report["disclaimer"] == saved["disclaimer"] == DISCLAIMER
    assert saved["level"] == "CRITICAL" and saved["reasons"] and saved["crossed_edges"]
    assert "affected" not in saved


def test_report_without_an_assessment_says_unknown(tmp_path):
    export_resection(_result(), tmp_path)
    report = json.loads((tmp_path / "resection_report.json").read_text(encoding="utf-8"))
    assert report["cut_assessment"]["level"] == "UNKNOWN"
    assert report["cut_assessment"]["disclaimer"] == DISCLAIMER


def test_flag_meshes_by_level():
    from src.gui.viewer.viewer_3d import FLAG_CUT_RADIUS_MM, flag_meshes
    result = _slab(_context())
    meshes = flag_meshes(result)
    assert set(meshes) == {"CRITICAL"} <= set(LEVEL_COLORS)
    bounds = meshes["CRITICAL"].bounds                 # from the cut at x = 22 to the tips
    assert bounds[0] == pytest.approx(22 - FLAG_CUT_RADIUS_MM, abs=1)
    assert bounds[1] == pytest.approx(34, abs=1)
    assert flag_meshes(assess_cut(_context(), _plane(90), LIMITS)) == {}


def test_most_severe_vessels_are_listed_first():
    from src.gui.tabs.report_text import crossed_vessel_priority

    def row(edge, level, ml, mm):
        return dict(edge=edge, level=level, remnant_affected_ml=ml, mean_diameter_mm=mm)
    rows = [row("wide", "EXPECTED", 0.0, 12.0), row("thin", "WARNING", 3.0, 2.0),
            row("large", "WARNING", 8.0, 2.0), row("thick", "WARNING", 3.0, 4.0),
            row("trunk", "CRITICAL", 1.0, 3.0)]
    assert [r["edge"] for r in sorted(rows, key=crossed_vessel_priority)] == [
        "trunk", "large", "thick", "thin", "wide"]


def test_snapshot_does_not_follow_the_case(tmp_path):
    manager = CaseManager()
    manager.set_nifti_case(tmp_path / "a.nii.gz", "ct a")
    manager.masks["liver"] = "liver a"
    frozen = manager.snapshot()
    frozen.masks["portal_vein"] = "read in the background"
    assert set(manager.masks) == {"liver"}
    manager.set_nifti_case(tmp_path / "b.nii.gz", "ct b")
    assert frozen.ct_volume == "ct a" and frozen.case_name.startswith("a")
    assert frozen.masks["liver"] == "liver a"


@pytest.fixture
def runner():
    from PySide6.QtWidgets import QApplication

    from src.gui.background import BackgroundRunner
    app = QApplication.instance() or QApplication([])
    background = BackgroundRunner()
    background.results = []
    background.finished.connect(lambda *answer: background.results.append(answer))

    def wait(count):
        end = time.monotonic() + 10
        while len(background.results) < count and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.001)
        assert len(background.results) == count
    background.wait = wait
    yield background
    background.shutdown()


def test_background_runs_the_newest_request_only(runner):
    release, ran = threading.Event(), []
    runner.submit("first", lambda: release.wait(10) and threading.current_thread())
    for token in ("second", "third"):
        runner.submit(token, lambda token=token: ran.append(token))
    release.set()
    runner.wait(2)
    assert [r[0] for r in runner.results] == ["first", "third"] and ran == ["third"]
    assert runner.results[0][1] is not threading.current_thread()


def test_background_error_is_reported_and_does_not_stop_the_next(runner):
    runner.submit("bad", lambda: 1 / 0)
    runner.wait(1)
    assert isinstance(runner.results[0][2], ZeroDivisionError)
    runner.submit("good", lambda: 7)
    runner.wait(2)
    assert runner.results[1] == ("good", 7, None)
