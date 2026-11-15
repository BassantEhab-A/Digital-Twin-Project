"""Mesh clipping of the liver surface: two closed portions, measured as geometry.

Every reference here is written from the analytic ellipsoid - semi-axes, plane
offset, the spherical-cap and section formulas - or from the voxel partition the
engine already makes. None of them calls `mesh_clip` to find out what it should
have produced.
"""
import os

import numpy as np
import pytest

pytest.importorskip("pyvista")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pyvista as pv                                                   # noqa: E402
from PySide6.QtWidgets import QApplication                             # noqa: E402

from src.gui.viewer.mesh_clip import (                                 # noqa: E402
    CUT_FACE_NUDGE_MM, MARGIN, RESECTED, REMAINING, clip_liver_mesh,
    is_clippable,
)
from src.gui.viewer.viewer_3d import build_mask_mesh                   # noqa: E402
from src.resection_module.cutting_plane import (                       # noqa: E402
    CuttingPlane, partition_liver,
)
from src.resection_module.resection_geometry import MultiPlaneCut, SplineCut  # noqa: E402
from tests.synthetic import make_volume                                # noqa: E402

SHAPE = (64, 90, 90)                       # (Z, Y, X)
SPACING = (1.2, 0.8, 0.8)                  # anisotropic, as a real CT is
CENTRE_MM = (54.0, 36.0, 25.6)             # patient mm, the middle of the grid
AXES_MM = (22.0, 16.0, 12.0)               # semi-axes (x, y, z) mm

DIRECTIONS = {
    "axial": (0, 0, 1),
    "sagittal": (1, 0, 0),
    "oblique": (2.0, 1.0, 3.0),
    "steep and off-axis": (0.9, 0.4, 0.1),
}


def ellipsoid(spacing=SPACING, centre=CENTRE_MM, axes=AXES_MM):
    """The digitised ellipsoid, in voxel (Z, Y, X) order, from millimetres."""
    z, y, x = np.indices(SHAPE)
    millimetres = np.stack([(x + 0.5) * spacing[0], (y + 0.5) * spacing[1],
                            (z + 0.5) * spacing[2]], axis=-1) - np.asarray(centre)
    scaled = millimetres / np.asarray(axes)
    return (scaled ** 2).sum(axis=-1) <= 1.0


@pytest.fixture
def liver_mesh():
    """The surface the viewer would clip, in patient millimetres."""
    volume = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING)
    return build_mask_mesh(volume, ellipsoid(), keep_largest=True)


# --------------------------------------------------------------- analytic truth
def test_the_liver_fits_inside_the_grid_it_is_digitised_in():
    """An analytic reference is only a reference if nothing was cropped away.

    The first run of these tests disagreed with the cap formula by 17 % and the
    disagreement was not in the clipper: the semi-axes reached past the last
    voxel centre, so the digitised ellipsoid was a truncated one and the mesh
    was a faithful picture of the wrong shape.
    """
    volume = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING)
    mask = ellipsoid()

    for index in range(3):
        occupied = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != index)))
        assert occupied[0] > 0 and occupied[-1] < mask.shape[index] - 1, (
            f"the liver touches the edge of the grid in axis {index}")

def analytic_cap_mm3(offset_mm, normal, axes=AXES_MM):
    """Volume of {x in ellipsoid : x.n >= offset_mm}, from the sphere's cap.

    The ellipsoid is the unit ball scaled by diag(axes); the plane's normal
    becomes m = (a_x n_x, a_y n_y, a_z n_z) and the cap height follows from the
    plane's distance to the centre in that stretched space.
    """
    normal = normal / np.linalg.norm(normal)
    length = np.linalg.norm(np.asarray(axes) * normal)
    if length == 0.0:
        return 0.0
    d = float(offset_mm) / length
    scale = float(np.prod(axes))
    ball = 4.0 / 3.0 * np.pi * scale
    if d >= 1.0:
        return 0.0
    if d <= -1.0:
        return ball
    return scale * np.pi * (1.0 - d) ** 2 * (2.0 + d) / 3.0


def analytic_section_mm2(offset_mm, normal, axes=AXES_MM):
    normal = normal / np.linalg.norm(normal)
    length = np.linalg.norm(np.asarray(axes) * normal)
    d = float(offset_mm) / length
    if abs(d) >= 1.0:
        return 0.0
    return np.pi * (1.0 - d * d) * float(np.prod(axes)) / length


# ------------------------------------------------------------------ the portions
def test_the_liver_surface_is_the_closed_input_the_filter_wants(liver_mesh):
    assert liver_mesh.n_open_edges == 0
    assert is_clippable(liver_mesh)


@pytest.mark.parametrize("label", sorted(DIRECTIONS))
def test_a_plane_splits_the_surface_into_two_closed_portions(liver_mesh, label):
    normal = DIRECTIONS[label]
    clip = clip_liver_mesh(liver_mesh, CuttingPlane(point=CENTRE_MM, normal=normal))

    assert clip.problem == "", clip.problem
    assert set(clip.portions) == {RESECTED, REMAINING}
    for portion in clip.portions.values():
        assert portion.n_open_edges == 0, "an open half is a hole, not a specimen"
        assert portion.is_manifold
        assert portion.n_cells > 100


@pytest.mark.parametrize("label", sorted(DIRECTIONS))
def test_the_portions_account_for_the_liver_that_was_divided(liver_mesh, label):
    clip = clip_liver_mesh(liver_mesh,
                           CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS[label]))

    assert clip.balance_cm3 == pytest.approx(0.0, abs=1e-6)
    assert clip.total_cm3 == pytest.approx(liver_mesh.volume / 1000.0, rel=1e-9)


@pytest.mark.parametrize("label,offset_mm", [
    ("axial", 0.0), ("axial", 6.0), ("sagittal", 0.0), ("oblique", 0.0),
    ("oblique", -9.0), ("steep and off-axis", 4.0),
])
def test_the_portions_are_the_analytic_ellipsoid_volumes(liver_mesh, label, offset_mm):
    """The clip answers to the analytic shape, at a plane whose mm is known.

    This is the test that found the half-voxel: a mesh placed at index rather
    than index + 0.5 is a faithful shape in the wrong spot, and the two halves
    disagreed with the analytic caps by exactly the slab between those frames.
    """
    normal = np.asarray(DIRECTIONS[label], dtype=float)
    normal /= np.linalg.norm(normal)
    point = np.asarray(CENTRE_MM) + offset_mm * normal
    clip = clip_liver_mesh(liver_mesh, CuttingPlane(point=point, normal=normal))

    taken = analytic_cap_mm3(offset_mm, normal) / 1000.0
    left = analytic_cap_mm3(-offset_mm, -normal) / 1000.0
    assert clip.volumes_cm3[RESECTED] == pytest.approx(taken, rel=0.02)
    assert clip.volumes_cm3[REMAINING] == pytest.approx(left, rel=0.02)


def test_moving_the_plane_moves_what_the_clip_takes(liver_mesh):
    """A dragged plane is a different cut, and the halves follow it (Phase 5 #4).

    The same surface clipped at two positions of one plane gives two different
    specimens, and each is the analytic cap of the position it was asked about -
    so a stale clip of the old plane cannot survive as the new answer.
    """
    normal = np.asarray(DIRECTIONS["sagittal"], dtype=float)
    normal /= np.linalg.norm(normal)
    here = clip_liver_mesh(liver_mesh, CuttingPlane(point=CENTRE_MM, normal=normal))
    moved = clip_liver_mesh(liver_mesh, CuttingPlane(
        point=np.asarray(CENTRE_MM) + 6.0 * normal, normal=normal))

    assert moved.volumes_cm3[RESECTED] != here.volumes_cm3[RESECTED]
    assert moved.volumes_cm3[RESECTED] < here.volumes_cm3[RESECTED]
    assert moved.volumes_cm3[REMAINING] > here.volumes_cm3[REMAINING]
    assert moved.volumes_cm3[RESECTED] == pytest.approx(
        analytic_cap_mm3(6.0, normal) / 1000.0, rel=0.02)
    assert moved.volumes_cm3[REMAINING] == pytest.approx(
        analytic_cap_mm3(-6.0, -normal) / 1000.0, rel=0.02)


@pytest.mark.parametrize("label", sorted(DIRECTIONS))
def test_the_cut_face_is_the_analytic_section_area(liver_mesh, label):
    normal = np.asarray(DIRECTIONS[label], dtype=float)
    normal /= np.linalg.norm(normal)
    clip = clip_liver_mesh(liver_mesh, CuttingPlane(point=CENTRE_MM, normal=normal))

    assert clip.cut_face_cm2 == pytest.approx(
        analytic_section_mm2(0.0, normal) / 100.0, rel=0.03)


@pytest.mark.parametrize("label", sorted(DIRECTIONS))
def test_the_drawn_cut_faces_are_the_section_disks_the_wound_is_made_of(liver_mesh,
                                                                       label):
    """Each face the clip hands the scene is a cap the plane actually built.

    Every point of a drawn face sits a nudge off its plane and no further - the
    cap cells were generated on the plane, everything else keeps a vertex away -
    and its area is the analytic section, because a cap fills the whole opening
    the plane cut out of that half.
    """
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS[label])
    normal = plane.normal_array
    clip = clip_liver_mesh(liver_mesh, plane)

    assert len(clip.cut_faces) == 2
    for face, side in zip(clip.cut_faces, (1.0, -1.0)):
        signed = (np.asarray(face.points) - np.asarray(plane.point)) @ normal
        assert np.allclose(signed, side * CUT_FACE_NUDGE_MM, atol=1e-5)
        assert face.area / 100.0 == pytest.approx(
            analytic_section_mm2(0.0, normal) / 100.0, rel=0.03)


def test_a_banded_plan_draws_the_two_faces_the_band_lies_between(liver_mesh):
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["axial"])
    normal = plane.normal_array
    band = 2.0
    clip = clip_liver_mesh(liver_mesh, plane, margin_mm=band)

    assert len(clip.cut_faces) == 2
    expected = [analytic_section_mm2(band, normal) / 100.0,
                analytic_section_mm2(-band, normal) / 100.0]
    for face, section_cm2 in zip(clip.cut_faces, expected):
        assert face.area / 100.0 == pytest.approx(section_cm2, rel=0.03)


@pytest.mark.parametrize("label", sorted(DIRECTIONS))
def test_the_specimen_is_the_side_the_normal_points_to(liver_mesh, label):
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS[label])
    normal = plane.normal_array
    clip = clip_liver_mesh(liver_mesh, plane)

    for region, expected in ((RESECTED, 1.0), (REMAINING, -1.0)):
        signed = (np.asarray(clip.portions[region].points)
                  - np.asarray(plane.point)) @ normal
        assert np.all(expected * signed >= -1e-6)


def test_the_mesh_volumes_and_the_voxel_volumes_describe_one_cut(liver_mesh):
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["oblique"])
    volume = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING)
    mask = ellipsoid()
    resected, remaining, _ = partition_liver(volume, mask, plane)
    voxel_mm3 = float(np.prod(SPACING))

    clip = clip_liver_mesh(liver_mesh, plane)
    assert clip.volumes_cm3[RESECTED] == pytest.approx(
        resected.sum() * voxel_mm3 / 1000.0, rel=0.03)
    assert clip.volumes_cm3[REMAINING] == pytest.approx(
        remaining.sum() * voxel_mm3 / 1000.0, rel=0.03)


# ------------------------------------------------------------------- the margins
def test_a_margin_takes_the_liver_in_three_closed_portions(liver_mesh):
    clip = clip_liver_mesh(liver_mesh,
                           CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["oblique"]),
                           margin_mm=4.0)

    assert set(clip.portions) == {RESECTED, MARGIN, REMAINING}
    for portion in clip.portions.values():
        assert portion.n_open_edges == 0 and portion.is_manifold
    assert clip.balance_cm3 == pytest.approx(0.0, abs=1e-6)


def test_the_band_is_the_slab_between_the_two_offsets(liver_mesh):
    normal = np.asarray(DIRECTIONS["axial"], dtype=float)
    plane = CuttingPlane(point=CENTRE_MM, normal=normal)
    clip = clip_liver_mesh(liver_mesh, plane, margin_mm=5.0)

    signed = (np.asarray(clip.portions[MARGIN].points)
              - np.asarray(plane.point)) @ normal
    assert np.all(np.abs(signed) <= 5.0 + 1e-6)
    assert np.abs(signed).max() == pytest.approx(5.0, abs=1e-6)


def test_a_wider_band_is_a_wider_band(liver_mesh):
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["steep and off-axis"])
    narrow = clip_liver_mesh(liver_mesh, plane, margin_mm=3.0)
    wide = clip_liver_mesh(liver_mesh, plane, margin_mm=9.0)

    assert narrow.volumes_cm3[MARGIN] < wide.volumes_cm3[MARGIN]
    assert narrow.volumes_cm3[RESECTED] > wide.volumes_cm3[RESECTED]
    for clip in (narrow, wide):
        assert clip.balance_cm3 == pytest.approx(0.0, abs=1e-6)


def test_the_band_matches_the_analytic_difference_of_two_caps(liver_mesh):
    normal = np.asarray(DIRECTIONS["oblique"], dtype=float)
    normal /= np.linalg.norm(normal)
    band_mm = 3.5
    clip = clip_liver_mesh(liver_mesh, CuttingPlane(point=CENTRE_MM, normal=normal),
                           margin_mm=band_mm)

    high = analytic_cap_mm3(band_mm, normal)      # above the specimen-side face
    low = analytic_cap_mm3(-band_mm, normal)      # above the remnant-side face
    assert clip.volumes_cm3[MARGIN] == pytest.approx((low - high) / 1000.0, rel=0.03)
    assert clip.volumes_cm3[RESECTED] == pytest.approx(high / 1000.0, rel=0.03)


# ---------------------------------------------------------------- what it refuses
def test_a_plane_outside_the_liver_leaves_the_whole_organ_as_remnant(liver_mesh):
    plane = CuttingPlane(point=np.asarray(CENTRE_MM) + 400.0 * np.array((0, 0, 1.0)),
                         normal=(0, 0, 1))
    clip = clip_liver_mesh(liver_mesh, plane)

    assert clip.portions[RESECTED].n_cells == 0
    assert RESECTED not in clip.volumes_cm3
    assert clip.volumes_cm3[REMAINING] == pytest.approx(clip.total_cm3, rel=1e-9)
    assert clip.remnant_percent == pytest.approx(100.0, rel=1e-9)


@pytest.mark.parametrize("cut", [
    MultiPlaneCut((CuttingPlane(point=(0, 0, 0), normal=(0, 0, 1)),
                   CuttingPlane(point=(0, 0, 0), normal=(1, 0, 0.4)))),
    SplineCut(normal=(0, 0, 1), control_points=((8, 0, 0), (0, 8, 0), (-8, 0, 0),
                                               (0, -8, 0))),
])
def test_a_surface_that_is_not_flat_says_so(liver_mesh, cut):
    clip = clip_liver_mesh(liver_mesh, cut)

    assert clip.portions == {}
    assert "not flat" in clip.problem
    assert clip.summary() == clip.problem


def test_an_open_surface_is_not_handed_to_the_filter():
    open_sheet = pv.Plane(i_resolution=8, j_resolution=8)

    assert not is_clippable(open_sheet)
    clip = clip_liver_mesh(open_sheet, CuttingPlane(point=(0, 0, 0), normal=(0, 0, 1)))
    assert clip.portions == {}
    assert "not a closed mesh" in clip.problem


def test_an_empty_mesh_is_refused_rather_than_crashing(liver_mesh):
    assert clip_liver_mesh(pv.PolyData(), CuttingPlane(
        point=CENTRE_MM, normal=(0, 0, 1))).portions == {}


# ------------------------------------------------------------- what it must not do
def test_the_surface_that_was_clipped_is_untouched(liver_mesh):
    before = np.asarray(liver_mesh.points).copy()
    count = liver_mesh.n_cells

    clip_liver_mesh(liver_mesh, CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["oblique"]),
                    margin_mm=2.0)

    assert np.array_equal(np.asarray(liver_mesh.points), before)
    assert liver_mesh.n_cells == count


def test_an_oblique_direction_matrix_and_anisotropic_spacing_still_clip():
    """The mesh is in patient mm; the plane is too, and nothing may be forgotten."""
    from tests.synthetic import rotated_direction

    spacing = (1.5, 1.0, 0.6)
    origin = (-20.0, 15.0, 7.0)
    direction = rotated_direction(24.0, axis="z")
    volume = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=spacing,
                         origin=origin, direction=direction)
    centre_index = np.array([(SHAPE[2] - 1) / 2, (SHAPE[1] - 1) / 2,
                             (SHAPE[0] - 1) / 2]) + 0.5
    centre = volume.voxel_to_patient(centre_index)
    axes = (20.0, 15.0, 11.0)

    z, y, x = np.indices(SHAPE)
    millimetres = np.asarray(volume.voxel_to_patient(
        np.stack([x, y, z], axis=-1) + 0.5), dtype=float) - centre
    mask = ((millimetres @ np.asarray(direction).reshape(3, 3)) ** 2
            / np.asarray(axes) ** 2).sum(axis=-1) <= 1.0

    mesh = build_mask_mesh(volume, mask, keep_largest=True)
    normal = np.array((1.0, 2.0, -0.5))
    normal /= np.linalg.norm(normal)
    plane = CuttingPlane(point=centre + 3.0 * normal, normal=normal)
    clip = clip_liver_mesh(mesh, plane)

    assert clip.problem == "", clip.problem
    assert clip.balance_cm3 == pytest.approx(0.0, abs=1e-6)
    resected, remaining, _ = partition_liver(volume, mask, plane)
    voxel_mm3 = float(np.prod(spacing))
    assert clip.volumes_cm3[RESECTED] == pytest.approx(
        resected.sum() * voxel_mm3 / 1000.0, rel=0.03)
    assert clip.volumes_cm3[REMAINING] == pytest.approx(
        remaining.sum() * voxel_mm3 / 1000.0, rel=0.03)

    banded = clip_liver_mesh(mesh, plane, margin_mm=2.5)
    assert banded.problem == "", banded.problem
    assert banded.balance_cm3 == pytest.approx(0.0, abs=1e-6)
    assert all(p.n_open_edges == 0 for p in banded.portions.values())


# ---------------------------------------------------------- the viewer's use of it
def specimen_and_remnant(volume, mask, plane):
    """The two halves of `mask`, classified in millimetres, not by the clipper.

    Full-shape arrays, because that is what the viewer is handed: the plan's
    masks say which voxels are liver, and the clip only divides them.
    """
    z, y, x = np.indices(mask.shape)
    millimetres = np.asarray(volume.voxel_to_patient(
        np.stack([x, y, z], axis=-1) + 0.5), dtype=float)
    signed = (millimetres - np.asarray(plane.point)) @ plane.normal_array
    return mask & (signed > 0.0), mask & (signed <= 0.0)


class FakeMask:
    def __init__(self, voxel_data):
        self.voxel_data = voxel_data


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def pane(qapp):
    """The 3D pane without its render window: a headless run has no GPU.

    Only the two methods that decide how a plan is drawn are exercised, so the
    scene itself is what is left out, not the geometry.
    """
    from src.gui.viewer.viewer_3d import VolumeViewer3D

    widget = VolumeViewer3D.__new__(VolumeViewer3D)
    widget.ct_volume = make_volume(np.zeros(SHAPE, dtype=np.int16),
                                   spacing=SPACING)
    widget._resection = None
    widget._resection_meshes = {}
    widget._resection_visible = {"resected": True, "remaining": True,
                                 "margin": True, "liver": False}
    widget._clip_input = None
    widget._clip = None
    widget.messages = []
    widget._set_status = widget.messages.append
    return widget


def liver_plan(pane, cut, margin_mm=0.0, mask=None):
    """What MainWindow hands the pane after a preview: two masks and the cut."""
    mask = ellipsoid() if mask is None else mask
    if isinstance(cut, CuttingPlane):
        resected, remaining = specimen_and_remnant(pane.ct_volume, mask, cut)
    else:
        # A wedge or an island arrives with masks from its own partition, which
        # the pane never needs to look at - it is not clipping them.
        resected, remaining = mask & (np.arange(mask.shape[2])[None, None, :] > 45), \
            mask & (np.arange(mask.shape[2])[None, None, :] <= 45)
    pane._resection = {"resected": FakeMask(resected),
                       "remaining": FakeMask(remaining),
                       "margin": None, "cut": cut, "margin_mm": float(margin_mm)}
    pane._clip_input = None
    pane._clip = None


def test_the_pane_divides_the_liver_the_plan_hands_it(pane):
    liver_plan(pane, CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["oblique"]))

    union = pane._liver_to_divide()
    assert np.array_equal(union, ellipsoid())


def test_a_plan_without_a_plane_to_clip_is_meshed_as_it_always_was(pane):
    liver_plan(pane, None)

    assert pane._clip_portions() is None
    assert pane._clip_input is None, "nothing was meshed for a clip nobody asked for"
    assert pane.messages == []


@pytest.mark.parametrize("label", sorted(DIRECTIONS))
def test_the_pane_draws_two_closed_portions_of_one_surface(pane, label):
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS[label])
    liver_plan(pane, plane)

    portions = pane._clip_portions()
    assert set(portions) == {RESECTED, REMAINING}
    for portion in portions.values():
        assert portion.n_open_edges == 0 and portion.is_manifold
        assert portion.n_cells > 100
    assert pane._clip[1].cut_faces, "the wound itself is part of what was clipped"
    assert pane.messages, "the pane says what it just measured"


def test_the_halves_the_pane_draws_are_the_halves_the_plan_reports(pane):
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["axial"])
    liver_plan(pane, plane)
    expected = specimen_and_remnant(pane.ct_volume, ellipsoid(), plane)
    voxel_mm3 = float(np.prod(SPACING))

    portions = pane._clip_portions()
    assert portions[RESECTED].volume / 1000.0 == pytest.approx(
        expected[0].sum() * voxel_mm3 / 1000.0, rel=0.03)
    assert portions[REMAINING].volume / 1000.0 == pytest.approx(
        expected[1].sum() * voxel_mm3 / 1000.0, rel=0.03)


def test_the_surface_is_meshed_once_however_the_band_is_toggled(pane):
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["oblique"])
    liver_plan(pane, plane, margin_mm=4.0)

    with_band = pane._clip_portions()
    assert set(with_band) == {RESECTED, MARGIN, REMAINING}
    surface = pane._clip_input

    pane._resection_visible["margin"] = False
    without = pane._clip_portions()

    assert pane._clip_input is surface, "hiding the band must not re-mesh the liver"
    assert set(without) == {RESECTED, REMAINING}
    assert without[REMAINING].volume > with_band[REMAINING].volume


def test_the_liver_that_was_clipped_still_has_all_its_voxels(pane):
    """Clipping is a view of the plan, never an edit of it (§6)."""
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["steep and off-axis"])
    liver_plan(pane, plane)
    before = np.asarray(pane._resection["remaining"].voxel_data).copy()

    pane._clip_portions()

    assert np.array_equal(pane._resection["remaining"].voxel_data, before)


@pytest.mark.parametrize("cut", [
    MultiPlaneCut((CuttingPlane(point=CENTRE_MM, normal=(0, 0, 1)),
                   CuttingPlane(point=CENTRE_MM, normal=(1, 0, 0.4)))),
    SplineCut(normal=(0, 0, 1), control_points=tuple(
        (CENTRE_MM[0] + 8.0 * np.cos(step), CENTRE_MM[1] + 8.0 * np.sin(step),
         CENTRE_MM[2]) for step in np.linspace(0, 2 * np.pi, 4, endpoint=False))),
])
def test_a_surface_that_is_not_a_plane_draws_mask_halves_and_says_nothing(pane, cut):
    """The refusal of an island is by design, so it is not worth a status line."""
    mask = ellipsoid()
    liver_plan(pane, cut, mask=mask)

    assert pane._clip_portions() is None
    assert pane._clip_input is None, "a surface that cannot clip must not be meshed"
    assert pane.messages == []


def test_a_new_plan_forgets_the_clip_the_old_plan_left_behind(pane):
    """§5: a remembered clip is only safe because it belongs to one plan.

    `show_resection` is the entry point MainWindow actually uses, and the scene
    itself is what is stubbed out here - the clip that follows is the real one.
    A moved plane has to be clipped afresh, and a plan that goes away has to
    take its halves with it.
    """
    pane._refresh_resection = lambda: None
    mask = ellipsoid()
    plane = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["axial"])
    resected, remaining = specimen_and_remnant(pane.ct_volume, mask, plane)
    pane.show_resection(FakeMask(resected), FakeMask(remaining), cut=plane)

    assert pane._clip_portions() is not None
    first_surface = pane._clip_input

    moved = CuttingPlane(point=CENTRE_MM, normal=DIRECTIONS["sagittal"])
    resected, remaining = specimen_and_remnant(pane.ct_volume, mask, moved)
    pane.show_resection(FakeMask(resected), FakeMask(remaining), cut=moved)
    assert pane._clip is None and pane._clip_input is None, \
        "the old plane's halves are still remembered"

    portions = pane._clip_portions()
    assert portions is not None and pane._clip_input is not first_surface
    expected = specimen_and_remnant(pane.ct_volume, mask, moved)
    voxel_mm3 = float(np.prod(SPACING))
    assert portions[RESECTED].volume / 1000.0 == pytest.approx(
        expected[0].sum() * voxel_mm3 / 1000.0, rel=0.03)

    pane.clear_resection()
    assert pane._clip is None and pane._clip_input is None
