"""Vascular graph on synthetic trees whose lengths, diameters and links are known."""
import json
import subprocess
import sys

import numpy as np
import pytest

from scripts.build_vascular_graphs import main
from src.core.medical_volume import MedicalVolume
from src.io.nifti_io import save_nifti
from src.vascular_module import build_vascular_graph, load_graph, save_graph

ISO = (0.8, 0.8, 0.8)
CT = (0.7, 0.7, 1.6)
THICK = (0.6, 0.6, 3.0)
AXIAL = np.eye(3)
_c, _s = np.cos(0.4), np.sin(0.4)
OBLIQUE = np.array([[_c, -_s, 0], [_s, _c, 0], [0, 0, 1]]) @ np.array(
    [[1, 0, 0], [0, _c, -_s], [0, _s, _c]])

# Y-shaped tree, LPS mm: (start, end, radius). Rounded ends, so the true
# centreline of each vessel runs exactly from start to end.
A, B = np.array([0.0, 0.0, 0.0]), np.array([4.0, 3.0, 40.0])
C, D = B + [26.0, 0.0, 22.0], B + [-20.0, 14.0, 18.0]
Y = [(A, B, 5.0), (B, C, 3.5), (B, D, 3.0)]


def _phantom(tubes, spacing=ISO, direction=AXIAL, also=()):
    """MedicalVolume of tubes with rounded ends, sampled at the voxel centres.

    `also`: more tubes the grid must have room for.
    """
    ends = np.array([p for a, b, _ in [*tubes, *also] for p in (a, b)]) @ direction
    low, high = ends.min(axis=0) - 9.0, ends.max(axis=0) + 9.0
    size = np.ceil((high - low) / spacing).astype(int)
    axes = [low[i] + np.arange(size[i]) * spacing[i] for i in range(3)]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    grid = np.stack([x, y, z], axis=-1) @ direction.T
    mask = np.zeros(grid.shape[:3], np.uint8)
    for a, b, radius in tubes:
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.clip((grid - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        mask |= np.linalg.norm(grid - a - t[..., None] * (b - a), axis=-1) <= radius
    volume = MedicalVolume(mask, tuple(spacing), tuple(direction @ low), tuple(direction.ravel()))
    volume.grid = grid
    return volume


def _like(volume, inside):
    return MedicalVolume(inside.astype(np.uint8), volume.spacing, volume.origin, volume.direction)


def _kinds(graph):
    return tuple(len(graph.nodes_of(k)) for k in ("root", "bifurcation", "endpoint"))


def _edge_to(graph, point):
    """The edge whose far end is nearest to a point."""
    nodes = {n.id: np.array(n.point_lps) for n in graph.nodes}
    return min(graph.edges, key=lambda e: np.linalg.norm(nodes[e.end_node] - point))


@pytest.mark.parametrize("spacing, direction", [
    (ISO, AXIAL), (CT, AXIAL), (THICK, AXIAL), (CT, OBLIQUE), (THICK, OBLIQUE)],
    ids=["isotropic", "CT", "thick slices", "CT oblique", "thick oblique"])
def test_y_tree_has_known_topology_and_measures(spacing, direction):
    graph = build_vascular_graph(_phantom(Y, spacing, direction), "portal", manual_roots=[A])
    assert _kinds(graph) == (1, 1, 2)
    assert not graph.loops_broken and not graph.disconnected
    trunk = _edge_to(graph, B)
    assert trunk.parent is None and len(trunk.children) == 2
    voxel = max(spacing)
    for (start, end, radius) in Y:
        edge = _edge_to(graph, end)
        line = np.array(edge.centerline_lps)
        # junction position and tips: about one of the coarsest voxels
        assert np.linalg.norm(line[0] - start) < 1.0 + voxel
        assert np.linalg.norm(line[-1] - end) < 1.0 + voxel
        assert edge.length_mm == pytest.approx(np.linalg.norm(end - start), abs=1.0 + voxel)
        assert edge.mean_diameter_mm == pytest.approx(2 * radius, abs=0.6)
        assert 2 * radius - 1.0 < edge.min_diameter_mm <= edge.mean_diameter_mm
        assert edge.diameter_reliable
        if edge is not trunk:
            assert edge.parent == trunk.id and edge.id in trunk.children


def test_minimum_diameter_finds_a_stenosis():
    tubes = [((0, 0, 0), (0, 0, 20), 4.0), ((0, 0, 20), (0, 0, 30), 2.0),
             ((0, 0, 30), (0, 0, 50), 4.0)]
    edge, = build_vascular_graph(_phantom(tubes, CT), "portal", manual_roots=[(0, 0, 0)]).edges
    assert edge.min_diameter_mm == pytest.approx(4.0, abs=0.8)
    assert edge.mean_diameter_mm > 6.0


def test_wall_bump_is_pruned_but_a_short_real_branch_stays():
    bump = ((0, 0, 20), (6.0, 0, 20), 1.5)            # sticks out 2.5 mm: a spur at 1.6 mm slices
    twig = ((0, 0, 35), (14.0, 0, 35), 1.5)           # sticks out 10.5 mm
    trunk = ((0, 0, 0), (0, 0, 55), 5.0)
    graph = build_vascular_graph(_phantom([trunk, bump, twig], CT), "portal",
                                 manual_roots=[(0, 0, 0)])
    assert _kinds(graph) == (1, 1, 2)
    assert np.linalg.norm(np.array(_edge_to(graph, (14, 0, 35)).centerline_lps[-1])
                          - (14, 0, 35)) < 2.6


def test_loop_is_opened_at_its_thinnest_place():
    """Two branches joined by a thin bridge: one loop, cut in the bridge."""
    left, right = np.array([-15.0, 0, 45]), np.array([15.0, 0, 45])
    tubes = [((0, 0, 0), (0, 0, 25), 4.0), ((0, 0, 25), left, 3.0), ((0, 0, 25), right, 3.0),
             (left, left + [0, 0, 20], 3.0), (right, right + [0, 0, 20], 3.0),
             (left, right, 1.2)]
    graph = build_vascular_graph(_phantom(tubes, CT), "portal", manual_roots=[(0, 0, 0)])
    loop, = graph.loops_broken
    assert abs(loop["point_lps"][0]) < 12.5 and loop["point_lps"][2] == pytest.approx(45, abs=2)
    assert loop["loop_length_mm"] == pytest.approx(80.0, rel=0.1)
    graph.check()


def test_disconnected_piece_is_reported_and_never_joined():
    gap = [(C + [7.0, 0, 6.0], C + [16.0, 0, 14.0], 2.0)]
    whole = _phantom(Y + gap, CT)
    graph = build_vascular_graph(whole, "portal", manual_roots=[A])
    assert _kinds(graph) == (1, 1, 2)
    piece, = graph.disconnected
    # surface gap = 9.22 - 3.5 - 2.0 mm; between voxel centres up to a voxel more
    assert 3.6 < piece["gap_mm"] < 3.8 + 1.8
    assert piece["volume_ml"] == pytest.approx(np.pi * 4 * (12.04 + 8 / 3) / 1000, rel=0.1)
    assert any("disconnected" in w for w in graph.warnings)
    alone = build_vascular_graph(_phantom(Y, CT, also=gap), "portal", manual_roots=[A])
    assert alone.edges == graph.edges


def test_one_voxel_gap_is_not_bridged_and_one_voxel_vessel_not_broken():
    mask = np.zeros((20, 20, 60), np.uint8)
    mask[8:12, 8:12, 5:30] = 1
    mask[8:12, 8:12, 31:55] = 1
    volume = MedicalVolume(mask, (0.7, 0.7, 2.0), (0, 0, 0), tuple(np.eye(3).ravel()))
    graph = build_vascular_graph(volume, "portal", manual_roots=[(4.2, 6.6, 19.0)])
    assert len(graph.disconnected) == 1 and len(graph.edges) == 1

    thin = np.zeros((20, 20, 20), np.uint8)
    thin[range(2, 18), range(2, 18), range(2, 18)] = 1            # joined by corners only
    volume = MedicalVolume(thin, (0.7, 0.7, 2.0), (0, 0, 0), tuple(np.eye(3).ravel()))
    graph = build_vascular_graph(volume, "portal", manual_roots=[(1.4, 1.4, 4.0)])
    edge, = graph.edges
    assert not graph.disconnected
    assert edge.length_mm == pytest.approx(15 * np.sqrt(2 * 0.7 ** 2 + 4), rel=0.06)


# ---------------------------------------------------------------- portal root
def _portal_with_tributaries():
    """The Y tree fed by a splenic and a mesenteric vein, wider than the branches."""
    return Y + [(A, A + [45.0, 0, -8.0], 4.0), (A, A + [0, 0, -45.0], 4.5)]


@pytest.mark.parametrize("spacing", [ISO, CT, THICK])
def test_portal_root_is_on_the_trunk_not_on_a_tributary(spacing):
    vessel = _phantom(_portal_with_tributaries(), spacing)
    liver = _like(vessel, vessel.grid[..., 2] > 36.0)
    graph = build_vascular_graph(vessel, "portal", liver=liver)
    assert _kinds(graph) == (1, 1, 2)
    # 20 mm upstream of the place where the trunk enters the liver
    expected = A + (B - A) / np.linalg.norm(B - A) * 16.2
    assert np.linalg.norm(np.array(graph.roots[0].point_lps) - expected) < 1.5 + max(spacing)
    side, = graph.excluded_upstream
    assert side["in_liver_mm"] == 0 and side["length_mm"] > 90


def test_portal_root_stops_at_the_confluence():
    """Trunk shorter than 20 mm outside the liver: the root is the confluence."""
    vessel = _phantom(_portal_with_tributaries(), CT)
    liver = _like(vessel, vessel.grid[..., 2] > 12.0)
    graph = build_vascular_graph(vessel, "portal", liver=liver)
    assert np.linalg.norm(np.array(graph.roots[0].point_lps) - A) < 3.0
    assert len(graph.excluded_upstream) == 2 and _kinds(graph) == (1, 1, 2)


def test_trunk_rule_can_pass_a_small_tributary(monkeypatch):
    gastric = (0.75 * B, 0.75 * B + [-25.0, 0, -4.0], 1.5)
    vessel = _phantom([*_portal_with_tributaries(), gastric], CT)
    liver = _like(vessel, vessel.grid[..., 2] > 36.0)
    roots = {}
    for stop in (True, False):
        monkeypatch.setattr("src.vascular_module.roots.is_confluence", lambda *_: stop)
        roots[stop] = build_vascular_graph(vessel, "portal", liver=liver).roots[0].point_lps[2]
    # the skeletons meet within one trunk radius of the tributary
    assert roots[True] == pytest.approx(30.0, abs=5.0) and roots[False] < 22.0


def test_portal_root_without_liver_must_be_given():
    vessel = _phantom(Y)
    with pytest.raises(ValueError, match="liver"):
        build_vascular_graph(vessel, "portal")
    with pytest.raises(ValueError, match="never enters"):
        build_vascular_graph(vessel, "portal", liver=_like(vessel, vessel.grid[..., 2] > 1e3))


def test_manual_portal_root_overrides_and_still_drops_upstream():
    vessel = _phantom(_portal_with_tributaries(), CT)
    liver = _like(vessel, vessel.grid[..., 2] > 36.0)
    middle = (A + B) / 2
    graph = build_vascular_graph(vessel, "portal", liver=liver, manual_roots=[middle])
    assert graph.root_method == "manual"
    assert np.linalg.norm(np.array(graph.roots[0].point_lps) - middle) < 1.5
    assert _kinds(graph) == (1, 1, 2)


@pytest.mark.parametrize("roots, message", [
    ([(200, 0, 0)], "away from"), ([A, B], "exactly one"), ([], "finite"),
    ([(np.nan, 0, 0)], "finite")])
def test_bad_manual_roots_are_refused(roots, message):
    with pytest.raises(ValueError, match=message):
        build_vascular_graph(_phantom(Y), "portal", manual_roots=roots)


# ---------------------------------------------------------------- hepatic roots
IVC = [((0, 0, -10), (0, 0, 70), 9.0)]
RIGHT = ((13.0, 0, 50), (45.0, 0, 20), 3.5)
LEFT = ((-13.0, 0, 50), (-42.0, 0, 25), 3.0)


def _hepatic(tubes, spacing=CT):
    vein = _phantom(tubes, spacing, also=IVC)
    ivc = _phantom(IVC, spacing, also=tubes)
    vein.voxel_data[ivc.voxel_data > 0] = 0
    return vein, ivc


def test_separate_hepatic_veins_each_get_a_root_at_the_ivc():
    orphan = ((30.0, 25.0, 5), (45.0, 25.0, 5), 2.0)
    vein, ivc = _hepatic([RIGHT, LEFT, orphan])
    graph = build_vascular_graph(vein, "hepatic", ivc=ivc)
    assert _kinds(graph) == (2, 0, 2)
    assert all(np.hypot(*n.point_lps[:2]) < 16.0 for n in graph.roots)
    assert len(graph.disconnected) == 1                      # far from the IVC: no root


def test_two_roots_of_one_piece_are_separated_at_the_thinnest_link():
    collateral = [((45, 0, 20), (30, 30, 20), 1.3), ((30, 30, 20), (-30, 30, 20), 1.3),
                  ((-30, 30, 20), (-42, 0, 25), 1.3)]
    vein, ivc = _hepatic([RIGHT, LEFT, *collateral])
    graph = build_vascular_graph(vein, "hepatic", ivc=ivc)
    assert len(graph.roots) == 2 and len(graph.root_separations) == 1
    assert not graph.loops_broken
    assert graph.root_separations[0]["diameter_mm"] < 3.4
    graph.check()


def test_vein_flattened_at_the_ivc_still_gets_a_root():
    """2.4 mm thick and 10 mm wide: judged by area, not by thickness."""
    _, ivc = _hepatic([RIGHT])
    x, y, z = np.moveaxis(ivc.grid, -1, 0)
    flat = (x > 8) & (x < 38) & (np.abs(y) < 5) & (np.abs(z - 40) <= 1.61)
    vein = _like(ivc, flat & (ivc.voxel_data == 0))
    graph = build_vascular_graph(vein, "hepatic", ivc=ivc)
    assert len(graph.roots) == 1 and np.hypot(*graph.roots[0].point_lps[:2]) < 16

    twig, ivc = _hepatic([((8.0, 0, 40), (38.0, 0, 40), 1.0)])
    with pytest.raises(ValueError, match="reaches the IVC"):
        build_vascular_graph(twig, "hepatic", ivc=ivc)


def test_hepatic_roots_from_labels_and_by_hand():
    vein, _ = _hepatic([RIGHT, LEFT])
    labels = np.zeros(vein.voxel_data.shape, np.uint8)
    near = (vein.voxel_data > 0) & (np.abs(vein.grid[..., 0]) < 12)
    labels[near & (vein.grid[..., 0] > 0)] = 1
    labels[near & (vein.grid[..., 0] < 0)] = 2
    given = build_vascular_graph(vein, "hepatic", root_labels=_like(vein, labels))
    by_hand = build_vascular_graph(vein, "hepatic", manual_roots=[RIGHT[0], LEFT[0]])
    assert _kinds(given) == _kinds(by_hand) == (2, 0, 2)
    with pytest.raises(ValueError, match="IVC"):
        build_vascular_graph(vein, "hepatic")


# ---------------------------------------------------------------- file, module
def test_json_round_trip_and_damaged_file(tmp_path):
    graph = build_vascular_graph(_phantom(Y, CT), "portal", manual_roots=[A])
    path = save_graph(graph, tmp_path / "portal_graph.json")
    assert load_graph(path) == graph
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["coordinate_system"].startswith("LPS")
    data["edges"][1]["parent"] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="parent"):
        load_graph(path)


def test_portal_and_hepatic_graphs_cannot_share_ids():
    portal = build_vascular_graph(_phantom(Y), "portal", manual_roots=[A])
    hepatic = build_vascular_graph(_phantom(Y), "hepatic", manual_roots=[A])
    assert not {n.id for n in portal.nodes} & {n.id for n in hepatic.nodes}
    with pytest.raises(ValueError):
        build_vascular_graph(_phantom(Y), "both", manual_roots=[A])


def test_wrong_grids_and_empty_masks_are_refused():
    vessel = _phantom(Y)
    with pytest.raises(ValueError, match="grid"):
        build_vascular_graph(vessel, "portal", liver=_phantom(Y, CT))
    with pytest.raises(ValueError, match="empty"):
        build_vascular_graph(_like(vessel, vessel.voxel_data * 0), "portal")
    with pytest.raises(ValueError, match="finest"):
        build_vascular_graph(vessel, "portal", manual_roots=[A], iso_mm=2.0)


def test_command_writes_two_separate_files(tmp_path, monkeypatch):
    portal = _phantom(_portal_with_tributaries(), CT)
    save_nifti(portal, str(tmp_path / "portal_vein.nii.gz"))
    save_nifti(portal, str(tmp_path / "hepatic_vein.nii.gz"))
    assert main([str(tmp_path)]) == 1                        # no liver, no IVC: no guess
    assert not list(tmp_path.glob("vascular/*"))
    save_nifti(_like(portal, portal.grid[..., 2] > 36.0), str(tmp_path / "liver.nii.gz"))
    roots = [str(v) for v in A]
    assert main([str(tmp_path), "--hepatic-root", *roots]) == 0
    folder = tmp_path / "vascular"
    assert load_graph(folder / "portal_graph.json").kind == "portal"
    assert load_graph(folder / "hepatic_graph.json").root_method == "manual"


def test_module_does_not_import_qt():
    code = ("import sys, src.vascular_module; "
            "sys.exit(any(m.startswith(('PySide', 'PyQt', 'pyvistaqt')) for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
