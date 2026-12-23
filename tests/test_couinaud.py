"""Couinaud mapping and territories on box-shaped livers with known answers."""
import json

import numpy as np
import pytest

from scripts.map_couinaud import main
from src.core.medical_volume import MedicalVolume
from src.io.nifti_io import load_nifti, save_nifti
from src.vascular_module import (Edge, Node, SegmentMap, VascularGraph, estimate_territories,
                                 map_hepatic_edges, map_portal_edges, save_graph)

CT = (0.8, 0.8, 1.6)
THICK = (0.7, 0.7, 3.0)
_c, _s = np.cos(0.4), np.sin(0.4)
OBLIQUE = np.array([[_c, -_s, 0], [_s, _c, 0], [0, 0, 1]])
HALF = np.array([40.0, 24.0, 24.0])               # half size of the liver box, mm


def _box(spacing=CT, direction=np.eye(3)):
    """Grid centred on LPS (0, 0, 0): (geometry volume, coordinates along the box axes)."""
    size = 2 * np.round((HALF + 6) / spacing).astype(int)        # even: 0 is between voxels
    low = -(size - 1) / 2 * np.array(spacing)
    axes = [low[i] + np.arange(size[i]) * spacing[i] for i in range(3)]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    volume = MedicalVolume(np.zeros(x.shape, np.uint8), spacing, tuple(direction @ low),
                           tuple(direction.ravel()))
    return volume, x, y, z


def _like(volume, inside):
    return MedicalVolume(np.asarray(inside, np.uint8), volume.spacing, volume.origin,
                         volume.direction)


def _segments(spacing=CT, direction=np.eye(3)):
    """Segment V for x < 0, segment VIII for x > 0. Returns (map, masks, liver)."""
    volume, x, y, z = _box(spacing, direction)
    liver = (abs(x) < HALF[0]) & (abs(y) < HALF[1]) & (abs(z) < HALF[2])
    masks = {5: _like(volume, liver & (x < 0)), 8: _like(volume, liver & (x > 0))}
    return SegmentMap.from_masks(masks), masks, _like(volume, liver)


def _graph(kind, lines, parents=None, diameter=3.0, direction=np.eye(3)):
    """Graph from polylines; parents[i] = index of the parent line, or None."""
    parents = parents or [None] * len(lines)
    graph, end_node = VascularGraph(kind), {}
    for i, (line, parent) in enumerate(zip(lines, parents)):
        line = (np.array(line, float) @ np.asarray(direction).T).tolist()
        if parent is None:
            start = f"r{i}"
            graph.nodes.append(Node(start, "root", line[0], diameter))
        else:
            start = end_node[parent]
        end_node[i] = f"n{i}"
        leaf = i not in parents
        graph.nodes.append(Node(f"n{i}", "endpoint" if leaf else "bifurcation", line[-1], diameter))
        graph.edges.append(Edge(
            f"e{i}", start, f"n{i}", None if parent is None else f"e{parent}",
            [f"e{j}" for j, p in enumerate(parents) if p == i], line,
            float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()), diameter, diameter))
    graph.check()
    return graph


@pytest.mark.parametrize("spacing", [CT, THICK])
@pytest.mark.parametrize("direction", [np.eye(3), OBLIQUE], ids=["axial", "oblique"])
def test_portal_length_fractions_are_exact(spacing, direction):
    segments, _, _ = _segments(spacing, direction)
    graph = _graph("portal", [[(-30, 1, 2), (10, 1, 2)],        # 30 mm in V, 10 mm in VIII
                              [(6, 0, 0), (36, 9, -4)],         # all in VIII
                              [(-60, 0, 0), (-32, 0, 0)]],      # 20 of 28 mm outside
                   direction=direction)
    split, single, hilar = map_portal_edges(graph, segments)
    assert split["fractions"] == pytest.approx({"V": 0.75, "VIII": 0.25}, abs=0.02)
    assert split["status"] == "ambiguous" and split["candidates"] == ["V", "VIII"]
    assert split["segment"] is None and split["reasons"] == ["spans several segments"]
    assert single["status"] == "assigned" and single["segment"] == "VIII"
    assert single["fractions"] == {"VIII": 1.0} and single["candidates"] == []
    assert hilar["status"] == "outside" and hilar["segment"] is None
    assert hilar["outside_fraction"] == pytest.approx(20 / 28, abs=0.03)
    assert hilar["fractions"]["V"] == pytest.approx(8 / 28, abs=0.03)


def test_portal_edge_along_a_border_is_ambiguous_although_inside_one_segment():
    segments, _, _ = _segments()
    row, = map_portal_edges(_graph("portal", [[(-0.6, -15, 0), (-0.6, 15, 0)]]), segments)
    assert row["fractions"] == {"V": 1.0}
    assert row["status"] == "ambiguous" and row["reasons"] == ["follows a segment border"]
    assert set(row["candidates"]) == {"V", "VIII"}


def test_edge_crossing_a_border_slightly_stays_assigned():
    segments, _, _ = _segments()
    row, = map_portal_edges(_graph("portal", [[(-36, 0, 0), (4, 0, 0)]]), segments)   # 90 / 10 %
    assert row["status"] == "assigned" and row["segment"] == "V"
    assert row["fractions"]["VIII"] == pytest.approx(0.1, abs=0.02)


@pytest.mark.parametrize("hole", [False, True], ids=["lumen labelled", "lumen left out"])
def test_hepatic_vein_between_segments_lists_both(hole):
    segments, masks, _ = _segments()
    if hole:                                    # masks that exclude an 8 mm wide vein
        volume, x, y, z = _box()
        lumen = np.hypot(x, z) < 4
        segments = SegmentMap.from_masks(
            {n: _like(volume, (m.voxel_data > 0) & ~lumen) for n, m in masks.items()})
    graph = _graph("hepatic", [[(0, -20, 0), (0, 20, 0)], [(20, -20, 0), (20, 20, 0)],
                               [(0, 0, 60), (0, 0, 40)], [(-40, 0, 9), (3, 0, 9)]], diameter=8.0)
    between, within, outside, tip = map_hepatic_edges(graph, segments)
    assert between["status"] == "between segments"
    assert between["adjacent_segments"] == ["V", "VIII"]
    assert between["adjacent_length_fractions"] == {"V": 1.0, "VIII": 1.0}
    assert within["adjacent_segments"] == ["VIII"] and within["status"] == "single segment"
    assert outside["adjacent_segments"] == [] and outside["status"] == "outside"
    # reaches VIII from x = -7 mm on: 10 of 43 mm
    assert tip["adjacent_length_fractions"]["VIII"] == pytest.approx(10 / 43, abs=0.03)


def test_wrong_graph_or_masks_are_refused():
    segments, masks, liver = _segments()
    with pytest.raises(ValueError, match="hepatic"):
        map_portal_edges(_graph("hepatic", [[(0, 0, 0), (9, 0, 0)]]), segments)
    with pytest.raises(ValueError, match="grid"):
        SegmentMap.from_masks({5: masks[5], 8: _segments(THICK)[1][8]})
    with pytest.raises(ValueError, match="1 to 8"):
        SegmentMap.from_masks({9: masks[5]})
    with pytest.raises(ValueError, match="empty"):
        SegmentMap.from_masks({5: _like(liver, liver.voxel_data * 0)})
    with pytest.raises(ValueError, match="inside the liver"):
        estimate_territories(_graph("portal", [[(0, 0, 90), (9, 0, 90)]]), liver)


def test_missing_and_overlapping_segments_are_reported():
    _, masks, liver = _segments()
    segments = SegmentMap.from_masks({5: masks[5], 8: liver})             # VIII covers V
    assert not (segments.labels == 5).any()
    assert any("two segments" in w for w in segments.warnings)
    assert any("No mask for segment I, II" in w for w in segments.warnings)


# ---------------------------------------------------------------- territories
@pytest.mark.parametrize("spacing", [CT, THICK])
@pytest.mark.parametrize("direction", [np.eye(3), OBLIQUE], ids=["axial", "oblique"])
def test_territory_border_is_halfway_between_branches(spacing, direction):
    """Branches at x = -25 and x = 5 mm: the border is the plane x = -10."""
    _, _, liver = _segments(spacing, direction)
    lines = [[(-25, -23, 0), (-25, 23, 0)], [(5, -23, 0), (5, 23, 0)]]
    result = estimate_territories(_graph("portal", lines, direction=direction), liver)
    x = _box(spacing, direction)[1]
    inside = liver.voxel_data > 0
    away = inside & (abs(x + 10) > spacing[0])
    assert (result.labels.voxel_data[away] == np.where(x[away] < -10, 1, 2)).all()
    total = inside.sum() * np.prod(spacing) / 1000
    left, right = result.rows
    assert left["territory_ml"] == pytest.approx(total * 30 / 80, rel=0.03)
    assert left["territory_ml"] + right["territory_ml"] == pytest.approx(total, abs=0.01)
    assert "GEOMETRIC APPROXIMATION" in result.label and result.kind == "portal supply"


def test_subtree_volume_adds_up_and_trunk_outside_the_liver_supplies_nothing():
    lines = [[(0, 0, -60), (0, 0, -30)], [(0, 0, -30), (-25, 0, 5)], [(0, 0, -30), (25, 0, 5)]]
    _, _, liver = _segments()
    result = estimate_territories(_graph("portal", lines, [None, 0, 0]), liver)
    trunk, left, right = result.rows
    assert trunk["territory_ml"] == 0 and trunk["median_distance_mm"] is None
    assert left["territory_ml"] == pytest.approx(right["territory_ml"], rel=0.03)
    total = (liver.voxel_data > 0).sum() * np.prod(CT) / 1000
    assert trunk["subtree_ml"] == pytest.approx(total, abs=0.01)
    assert set(np.unique(result.labels.voxel_data)) == {0, 2, 3}
    assert ((result.labels.voxel_data > 0) == (liver.voxel_data > 0)).all()


def test_command_end_to_end(tmp_path, capsys):
    _, masks, liver = _segments()
    folder = tmp_path / "vascular"
    portal = _graph("portal", [[(-30, 0, 0), (-8, 0, 0)]])
    save_graph(portal, folder / "portal_graph.json")
    save_graph(_graph("hepatic", [[(0, -20, 0), (0, 20, 0)]]), folder / "hepatic_graph.json")
    assert main([str(tmp_path)]) == 1                          # no segments yet
    assert len(list(folder.iterdir())) == 2
    for number, mask in masks.items():
        save_nifti(mask, str(tmp_path / f"liver_segment_{number}.nii.gz"))
    assert main([str(tmp_path)]) == 0
    assert "GEOMETRIC APPROXIMATION" in capsys.readouterr().out
    report = json.loads((folder / "portal_couinaud.json").read_text(encoding="utf-8"))
    assert report["edges"][0]["segment"] == "V"
    assert report["graph_sha256"] == portal.fingerprint()
    assert report["territories"]["label"].startswith("GEOMETRIC APPROXIMATION")
    hepatic = json.loads((folder / "hepatic_couinaud.json").read_text(encoding="utf-8"))
    assert hepatic["edges"][0]["adjacent_segments"] == ["V", "VIII"]
    labels = load_nifti(str(folder / "portal_territories_approx.nii.gz"))
    assert ((labels.voxel_data > 0) == (liver.voxel_data > 0)).all()
