"""Stage 5 - the advanced cutting surfaces.

Each surface is checked twice: against its own definition (a union of planes,
an island swept through a loop, a plane pushed out by a curved patch) and
against a slow reference that asks the volume where every voxel centre sits,
so an axis-order or direction-matrix mistake cannot hide.
"""
import numpy as np
import pytest

from src.resection_module.cutting_plane import (
    CuttingPlane,
    in_plane_axes,
    liver_bounding_box,
    liver_centre_mm,
    partition_liver,
)
from src.resection_module.geometry import bbox_axes, crop_to_bbox
from src.resection_module.resection_geometry import (
    BezierCut,
    MultiPlaneCut,
    SplineCut,
    catmull_rom_closed,
    cut_from_parameters,
    inside_polygon,
)
from synthetic import IDENTITY_3X3, box_mask, make_volume, rotated_direction

SHAPE = (16, 20, 20)              # (Z, Y, X)
SPACING = (1.0, 1.5, 2.0)         # (X, Y, Z)

LIVER_BOX = (2, 13, 3, 16, 4, 15)


def liver_case(direction=IDENTITY_3X3, origin=(0.0, 0.0, 0.0)):
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING,
                     origin=origin, direction=direction)
    return ct, box_mask(SHAPE, *LIVER_BOX)


def voxel_centres_mm(volume, box):
    """Patient mm of every voxel centre in `box`, as (Z, Y, X, 3)."""
    i, j, k = (axis.ravel() + 0.5 for axis in bbox_axes(box)[::-1])
    grid = np.stack(np.meshgrid(i, j, k, indexing="ij"), axis=-1)
    grid = grid.transpose(2, 1, 0, 3)
    return grid, volume.voxel_to_patient(grid.reshape(-1, 3))


# ------------------------------------------------------------------ spline maths
def test_catmull_rom_interpolates_every_control_point():
    corners = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    curve = catmull_rom_closed(corners, samples_per_segment=6)

    assert len(curve) == 4 * 6
    for corner in corners:
        assert np.any(np.all(np.isclose(curve, corner), axis=1))


def test_catmull_rom_needs_a_closed_shape():
    with pytest.raises(ValueError, match="three"):
        catmull_rom_closed([(0.0, 0.0), (1.0, 1.0)])


def test_inside_polygon_is_even_odd_so_a_star_has_a_hole():
    pentagon = [(10.0 * np.cos(np.deg2rad(a)), 10.0 * np.sin(np.deg2rad(a)))
                for a in (90.0, 162.0, 234.0, 306.0, 18.0)]
    pentagram = [pentagon[i] for i in (0, 2, 4, 1, 3)]
    square = [(0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0)]

    inside_square = inside_polygon(np.array([4.0, 9.0]), np.array([4.0, 4.0]), square)
    assert inside_square.tolist() == [True, False]
    # The middle of a pentagram has winding number 2, so even-odd puts it outside.
    inside_star = inside_polygon(np.array([0.0, 0.0]), np.array([0.0, 8.5]), pentagram)
    assert inside_star.tolist() == [False, True]


# ------------------------------------------------------------------ multi-plane
def test_multi_plane_removes_the_union_of_its_planes():
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    centre = liver_centre_mm(ct, liver)
    first = CuttingPlane(point=centre, normal=(0, 0, 1))
    second = CuttingPlane(point=centre, normal=(0, 1, 0))

    removed = MultiPlaneCut((first, second)).removes(ct, box)

    assert np.array_equal(removed,
                          first.removes(ct, box) | second.removes(ct, box))


def test_two_planes_with_the_same_surface_are_one_cut():
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    plane = CuttingPlane(point=liver_centre_mm(ct, liver), normal=(1, 1, 0))
    wedge = MultiPlaneCut((plane, plane.rotated((0, 0, 1), 25.0)))

    both = wedge.removes(ct, box)

    assert np.array_equal(both | plane.removes(ct, box), both)
    assert wedge.label == "2 cutting planes"


def test_multi_plane_needs_two_planes():
    with pytest.raises(ValueError, match="two planes"):
        MultiPlaneCut((CuttingPlane(point=(0, 0, 0), normal=(0, 0, 1)),))


def test_the_wedge_still_partitions_the_liver_exactly():
    ct, liver = liver_case()
    centre = liver_centre_mm(ct, liver)
    base = CuttingPlane(point=centre, normal=(0, 0, 1))
    hinge = base.rotated(in_plane_axes(base.normal)[0], 30.0)

    resected, remaining, box = partition_liver(ct, liver, MultiPlaneCut((base, hinge)))

    liver_crop = crop_to_bbox(liver, box) > 0
    assert not (resected & remaining).any()
    assert np.array_equal(resected | remaining, liver_crop)


# ------------------------------------------------------------------ spline island
def test_spline_island_follows_its_loop_and_its_sweep():
    ct, liver = liver_case(direction=rotated_direction(35.0, "y"),
                           origin=(12.0, -3.0, 7.0))
    box = liver_bounding_box(liver)
    cut = SplineCut.ellipse(liver_centre_mm(ct, liver), (0, 0, 1),
                            radius_mm=6.0, sweep_mm=9.0)

    removed = cut.removes(ct, box)

    grid, points = voxel_centres_mm(ct, box)
    offset = points - cut.centre_mm
    u_axis, v_axis = in_plane_axes(cut.normal)
    inside = inside_polygon(offset @ u_axis, offset @ v_axis, cut.loop_uv())
    expected = (inside & (np.abs(offset @ cut.normal_array) <= 4.5)).reshape(
        grid.shape[:3])

    assert removed.dtype == bool
    assert np.array_equal(removed, expected)


def test_the_island_area_grows_with_the_square_of_the_radius():
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    centre = liver_centre_mm(ct, liver)
    small = SplineCut.ellipse(centre, (0, 0, 1), radius_mm=3.0, sweep_mm=40.0)
    large = SplineCut.ellipse(centre, (0, 0, 1), radius_mm=6.0, sweep_mm=40.0)

    ratio = (large.removes(ct, box).sum() / small.removes(ct, box).sum())

    assert ratio == pytest.approx(4.0, rel=0.2)


def test_the_sweep_decides_how_many_slices_the_island_cuts():
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    # The middle of a voxel: the island's slab is then whole slices, at 2 mm
    # of Z spacing.
    centre = ct.voxel_to_patient((9.5, 9.5, 8.5))

    slices = []
    for sweep in (2.0, 6.0):
        cut = SplineCut.ellipse(centre, (0, 0, 1), radius_mm=5.0, sweep_mm=sweep)
        removed = cut.removes(ct, box)
        slices.append(int(np.count_nonzero(removed.any(axis=(1, 2)))))

    assert slices == [1, 3]        # |w| <= 1 mm, then <= 3 mm


def test_spline_needs_a_real_loop():
    centre = (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="three"):
        SplineCut(normal=(0, 0, 1), control_points=[centre, centre])
    with pytest.raises(ValueError, match="finite"):
        SplineCut(normal=(0, 0, 1),
                  control_points=[(0, 0, 0), (1, 0, 0), (0, np.nan, 0)])
    with pytest.raises(ValueError, match="radius"):
        SplineCut.ellipse(centre, (0, 0, 1), radius_mm=0.0)
    with pytest.raises(ValueError, match="sweep"):
        SplineCut(normal=(0, 0, 1), control_points=[(0, 0, 0), (4, 0, 0), (0, 4, 0)],
                  sweep_mm=0.0)


def test_the_island_surface_is_positive_only_inside_the_island():
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    cut = SplineCut.ellipse(liver_centre_mm(ct, liver), (0, 0, 1),
                            radius_mm=5.0, sweep_mm=8.0)

    distance = cut.signed_distance_mm(ct, box)
    removed = cut.removes(ct, box)

    assert distance[removed].min() >= 0.0
    assert distance[~removed].max() <= 0.0


# ------------------------------------------------------------------ bezier surface
def reference_patch_heights(volume, plane, box, bulge_mm, half_width, half_height):
    """height - bump(u, v), evaluated voxel centre by voxel centre."""
    grid, points = voxel_centres_mm(volume, box)
    offset = points - np.asarray(plane.point, dtype=float)
    u_axis, v_axis = in_plane_axes(plane.normal_array)
    height = offset @ plane.normal_array
    if not bulge_mm:
        return height.reshape(grid.shape[:3]), None

    u, v = offset @ u_axis, offset @ v_axis
    inside = (np.abs(u) <= half_width) & (np.abs(v) <= half_height)
    t = np.clip((u / half_width + 1.0) * 0.5, 0.0, 1.0)
    s = np.clip((v / half_height + 1.0) * 0.5, 0.0, 1.0)
    bump = np.where(inside, 3 * t * (1 - t) * 3 * s * (1 - s) * bulge_mm, 0.0)
    return (height - bump).reshape(grid.shape[:3]), inside.reshape(grid.shape[:3])


def bezier_for(ct, bulge_mm, half=60.0):
    plane = CuttingPlane(point=liver_centre_mm(ct, box_mask(SHAPE, *LIVER_BOX)),
                         normal=(0, 0, 1))
    return plane, BezierCut(plane, bulge_mm=bulge_mm, half_width_mm=half,
                            half_height_mm=half)


@pytest.mark.parametrize("bulge_mm", [0.0, 12.0, -20.0])
def test_the_bulge_moves_the_surface_by_the_patch_height(bulge_mm):
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    plane, cut = bezier_for(ct, bulge_mm)

    distance = cut.signed_distance_mm(ct, box)
    removed = cut.removes(ct, box)

    height, _ = reference_patch_heights(ct, plane, box, bulge_mm, 60.0, 60.0)
    assert np.allclose(distance, height, atol=1e-3)
    assert np.array_equal(removed, distance > 0.0)
    # A voxel that sits within a micron of the surface can be classified either
    # way by float32, so the reference is only compared where it is decisive.
    decided = np.abs(height) > 1e-3
    assert np.array_equal(removed[decided], (height > 0.0)[decided])


def test_a_positive_bulge_takes_the_surface_out_of_the_specimen():
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    counts = []
    for bulge in (-20.0, 0.0, 20.0):
        counts.append(int(bezier_for(ct, bulge)[1].removes(ct, box).sum()))

    assert counts[0] > counts[1] > counts[2]


def test_the_patch_leaves_the_rest_of_the_plane_untouched():
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    plane, cut = bezier_for(ct, 12.0, half=3.0)

    removed = cut.removes(ct, box)
    _, patch = reference_patch_heights(ct, plane, box, 12.0, 3.0, 3.0)

    assert np.array_equal(removed[~patch], plane.removes(ct, box)[~patch])


def test_a_flat_bezier_is_the_plane_it_is_built_on():
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    plane, cut = bezier_for(ct, 0.0)

    assert np.array_equal(cut.removes(ct, box), plane.removes(ct, box))
    assert cut.label == "Flat plane"
    assert bezier_for(ct, 6.0)[1].label == "Curved surface"


def test_the_patch_needs_positive_sizes():
    plane = CuttingPlane(point=(0, 0, 0), normal=(0, 0, 1))
    with pytest.raises(ValueError, match="half-sizes"):
        BezierCut(plane, half_width_mm=0.0)


def test_a_curved_surface_still_partitions_the_liver_exactly():
    ct, liver = liver_case()
    plane, cut = bezier_for(ct, 14.0)

    resected, remaining, box = partition_liver(ct, liver, cut)

    liver_crop = crop_to_bbox(liver, box) > 0
    assert np.array_equal(resected | remaining, liver_crop)
    assert not (resected & remaining).any()


# ------------------------------------------------------------------ reproducibility
def cuts_for(ct):
    centre = liver_centre_mm(ct, box_mask(SHAPE, *LIVER_BOX))
    plane = CuttingPlane(point=centre, normal=(1, 2, 3))
    return [
        plane,
        MultiPlaneCut((plane, plane.rotated((0, 0, 1), 40.0))),
        SplineCut.ellipse(centre, (0, 1, 2), radius_mm=7.0, sweep_mm=30.0),
        BezierCut(plane, bulge_mm=9.0, half_width_mm=25.0, half_height_mm=30.0),
    ]


@pytest.mark.parametrize("index", range(4))
def test_every_cut_can_be_rebuilt_from_its_parameters(index):
    ct, liver = liver_case()
    box = liver_bounding_box(liver)
    cut = cuts_for(ct)[index]

    rebuilt = cut_from_parameters(cut.parameters())

    assert type(rebuilt) is type(cut)
    assert rebuilt.label == cut.label
    # Re-normalising a stored unit vector costs a last bit, which is nothing
    # next to a voxel edge; what a report has to promise is that the rebuilt
    # surface removes exactly the same voxels.
    assert np.array_equal(rebuilt.removes(ct, box), cut.removes(ct, box))


def test_an_unknown_method_says_what_it_expected():
    with pytest.raises(ValueError, match="Unknown cutting method"):
        cut_from_parameters({"method": "laser"})
