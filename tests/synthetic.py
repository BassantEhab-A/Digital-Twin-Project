"""Synthetic volumes shared by the resection tests.

Small grids with known geometry, as the plan asks: anisotropic spacing,
non-zero origin and non-identity direction matrices are all part of the set,
so a mistake in the axis order or in the direction matrix cannot hide.
"""
import numpy as np

from src.core.medical_volume import MedicalVolume

IDENTITY_3X3 = (1, 0, 0, 0, 1, 0, 0, 0, 1)


def make_volume(voxel_data, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0),
                direction=IDENTITY_3X3):
    return MedicalVolume(voxel_data=voxel_data, spacing=spacing, origin=origin,
                         direction=direction)


def rotated_direction(angle_deg: float, axis: str = "z"):
    """Flattened direction matrix rotated `angle_deg` about a patient axis."""
    angle = np.deg2rad(angle_deg)
    cosine, sine = np.cos(angle), np.sin(angle)
    if axis == "z":
        matrix = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    elif axis == "y":
        matrix = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
    else:
        matrix = np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]])
    return tuple(matrix.ravel())


def box_mask(shape, z0, z1, y0, y1, x0, x1):
    """(Z, Y, X) binary mask with an inclusive voxel box."""
    mask = np.zeros(shape, dtype=np.uint8)
    mask[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1] = 1
    return mask


def l_mask(shape, box, notch):
    """A convex box with a smaller box taken out of it: an L, so concave.

    A concave mask is the one that catches an algorithm that only ever checked
    a bounding box - the box of the liver and the liver itself disagree about
    a corner that has been cut out of it, and a cut through that corner can
    only be measured right by counting voxels.
    """
    mask = box_mask(shape, *box)
    mask[notch[0]:notch[1] + 1, notch[2]:notch[3] + 1, notch[4]:notch[5] + 1] = 0
    return mask


def two_blob_mask(shape, first, second):
    """Two disconnected pieces of tissue, as a post-operative remnant can be.

    `keep_largest` policies and any meshing step are the interesting failures
    here: the volume of two blobs is the sum of the two, and a mask with two
    components must still partition exactly.
    """
    mask = box_mask(shape, *first)
    mask |= box_mask(shape, *second)
    return mask



def sphere_mask(shape, centre_ijk, radius_mm, spacing):
    """Binary mask of a sphere measured from voxel centres, in millimetres.

    centre_ijk is a continuous (i, j, k) = (X, Y, Z) index, so the centre of
    voxel (4, 5, 6) is (4.5, 5.5, 6.5).
    """
    k, j, i = (np.ogrid[0:shape[0], 0:shape[1], 0:shape[2]])
    distance = np.sqrt(
        ((i + 0.5 - centre_ijk[0]) * spacing[0]) ** 2
        + ((j + 0.5 - centre_ijk[1]) * spacing[1]) ** 2
        + ((k + 0.5 - centre_ijk[2]) * spacing[2]) ** 2
    )
    return (distance <= radius_mm).astype(np.uint8)
