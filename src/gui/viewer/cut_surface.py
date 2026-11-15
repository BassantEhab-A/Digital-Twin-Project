"""The cutting surface as a mesh, for every method the tab can place.

Keeping this out of `VolumeViewer3D` means the pane only ever receives a
PolyData in patient millimetres: it never learns what a spline loop is, and the
mapping from a `Cut` to its picture can be tested without a window.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from src.gui.viewer.viewer_3d import build_cutting_plane_mesh, mask_bounds_mm
from src.resection_module.cutting_plane import Cut, CuttingPlane, liver_bounding_box
from src.resection_module.geometry import (
    cropped_volume,
    grid_box,
    resampled_geometry,
    voxels_for_mm,
)

# The surface is an indicator, not a measurement: samples across the liver is
# enough to see where the cut goes, and it costs milliseconds to mesh.
SAMPLES_PER_AXIS = 40
# Draw a little past the organ, so the surface reads as a cut and not as a hole.
SURFACE_PADDING_MM = 10.0


def build_cut_surface(cut, ct_volume, liver_mask, samples: int = SAMPLES_PER_AXIS):
    """Picture the cutting surface of `cut`; None when there is nothing to draw."""
    if cut is None:
        return None
    if isinstance(cut, CuttingPlane):
        # The flat plane is the method the user drags most, so it is drawn as
        # the exact quad it is rather than as a sampled approximation of one.
        # The organ itself sets the size of the quad, so the caller never has to
        # know what the viewer's scene bounds happen to be.
        return build_cutting_plane_mesh(
            cut.point, cut.normal, mask_bounds_mm(ct_volume, liver_mask))
    return build_level_set_surface(cut, ct_volume, liver_mask, samples)


def build_level_set_surface(cut: Cut, ct_volume, liver_mask,
                            samples: int = SAMPLES_PER_AXIS):
    """The zero-distance set of any cut, meshed on a coarse grid.

    Every `Cut` can say how far a voxel centre sits from its own surface, so
    one contour draws the island and any surface added later, without a new
    branch here.
    """
    box = liver_bounding_box(
        liver_mask, voxels_for_mm(ct_volume.spacing_zyx, SURFACE_PADDING_MM))
    crop = cropped_volume(ct_volume, box)
    scale = max(shape / samples for shape in crop.voxel_data.shape)
    grid = resampled_geometry(crop, scale)

    distance = cut.signed_distance_mm(grid, grid_box(grid.voxel_data.shape))
    scalars = np.ascontiguousarray(distance.transpose(2, 1, 0))

    image = pv.ImageData(dimensions=grid.voxel_data.shape[::-1])
    image.point_data["distance"] = scalars.ravel(order="F")
    mesh = image.contour([0.0], scalars="distance", method="marching_cubes")
    if mesh.n_points == 0:
        # A surface that misses the organ entirely has nothing to show, and an
        # empty mesh is one PyVista refuses to draw.
        return None

    # The distance is defined at the coarse grid's voxel CENTRES, which sit half
    # a coarse cell from its integer indices, so the zero crossing at fractional
    # index p is at p + 0.5 - the same half-cell correction `axis_affine` makes
    # when it measures. Without it the drawn surface sat between a quarter and a
    # whole cell ahead of the plane that actually divides the liver.
    mesh.points = grid.voxel_to_patient(
        np.asarray(mesh.points, dtype=float) + 0.5)
    return mesh

