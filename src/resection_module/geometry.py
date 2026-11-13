"""Geometry shared by the resection modules.

Arrays follow the project convention: voxel data is indexed (Z, Y, X) while
spacing, origin, direction and every point are (X, Y, Z) - the SimpleITK
order used by :class:`src.core.medical_volume.MedicalVolume`.

Keeping the conversions here means one definition of "where is this voxel in
the patient", which the cutting geometry, distance maps and resectogram all
depend on.
"""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from src.core.medical_volume import MedicalVolume, geometry_mismatch

# Inclusive voxel index bounds (z0, z1, y0, y1, x0, x1) - the order of the
# array axes, so a bounding box can be applied to a (Z, Y, X) array directly.
BoundingBox = tuple[int, int, int, int, int, int]


# ------------------------------------------------------------------ bounding boxes
def bounding_box(mask, margin_voxels=0) -> BoundingBox | None:
    """Inclusive (z0, z1, y0, y1, x0, x1) box around a mask, or None if empty.

    `margin_voxels` grows the box on every side, clipped to the array; pass
    one number or one per array axis (Z, Y, X) when the margin is physical
    and the spacing is anisotropic.
    """
    binary = np.asarray(mask) > 0
    if not binary.any():
        return None

    if np.isscalar(margin_voxels):
        margins = (int(margin_voxels),) * 3
    else:
        margins = tuple(int(m) for m in margin_voxels)
        if len(margins) != 3:
            raise ValueError("margin_voxels must be one number or one per axis")

    shape = binary.shape
    boxes = []
    for axis, extent in enumerate(shape):
        projection = binary.any(axis=tuple(a for a in range(3) if a != axis))
        indices = np.flatnonzero(projection)
        first = max(0, int(indices[0]) - margins[axis])
        last = min(extent - 1, int(indices[-1]) + margins[axis])
        boxes.append((first, last))

    z_box, y_box, x_box = boxes
    return (z_box[0], z_box[1], y_box[0], y_box[1], x_box[0], x_box[1])


def voxels_for_mm(spacing_zyx, margin_mm: float) -> tuple[int, int, int]:
    """Voxels needed per array axis to cover a physical margin (never zero)."""
    return tuple(max(1, int(np.ceil(margin_mm / float(s)))) for s in spacing_zyx)


def grid_box(shape_zyx) -> BoundingBox:
    """The inclusive bounding box of a whole (Z, Y, X) array."""
    z, y, x = shape_zyx
    return (0, z - 1, 0, y - 1, 0, x - 1)


def bbox_slices(bbox: BoundingBox):
    """Slices that select a bounding box from a (Z, Y, X) array."""
    z0, z1, y0, y1, x0, x1 = bbox
    return (slice(z0, z1 + 1), slice(y0, y1 + 1), slice(x0, x1 + 1))


def crop_to_bbox(array, bbox: BoundingBox):
    """Return the part of a (Z, Y, X) array inside `bbox` (no copy when whole)."""
    array = np.asarray(array)
    if bbox == (0, array.shape[0] - 1, 0, array.shape[1] - 1, 0, array.shape[2] - 1):
        return array
    return array[bbox_slices(bbox)]


def place_in_bbox(array, bbox: BoundingBox, shape) -> np.ndarray:
    """Inverse of :func:`crop_to_bbox`: embed a cropped array into `shape`."""
    full = np.zeros(shape, dtype=array.dtype)
    full[bbox_slices(bbox)] = array
    return full


def bbox_axes(bbox: BoundingBox):
    """Three broadcastable 1-D index arrays (k, j, i) for the box.

    Broadcasting them against each other yields (Z, Y, X) index grids without
    building three full-size integer arrays.
    """
    z0, z1, y0, y1, x0, x1 = bbox
    return (
        np.arange(z0, z1 + 1, dtype=float).reshape(-1, 1, 1),
        np.arange(y0, y1 + 1, dtype=float).reshape(1, -1, 1),
        np.arange(x0, x1 + 1, dtype=float).reshape(1, 1, -1),
    )


# ------------------------------------------------------------------ index <-> mm fields
def axis_affine(volume: MedicalVolume, axis, reference):
    """`(x - reference) . axis` at voxel centres, as an affine function of the index.

    Returns `(base, gradient_zyx)` such that the value at voxel (k, j, i) is
    `base + gradient . (k, j, i)`. Working in this form keeps every cut to three
    1-D arrays: a plane, a spline or a Bézier surface all classify voxels with
    the same arithmetic, and none of them needs a full-size coordinate grid.
    """
    axis = np.asarray(axis, dtype=float)
    spacing = np.asarray(volume.spacing, dtype=float)
    gradient_xyz = spacing * (volume.direction_matrix.T @ axis)
    base = float((np.asarray(volume.origin, dtype=float)
                  - np.asarray(reference, dtype=float)) @ axis
                 + 0.5 * float(gradient_xyz.sum()))
    return base, gradient_xyz[::-1]


def affine_values(affine, bbox: BoundingBox, dtype=np.float32) -> np.ndarray:
    """Evaluate an `axis_affine` result over a bounding box."""
    base, gradient = affine
    k, j, i = bbox_axes(bbox)
    return (base + gradient[0] * k + gradient[1] * j + gradient[2] * i).astype(dtype)


# ------------------------------------------------------------------ alignment
def require_aligned_masks(reference: MedicalVolume, masks: dict) -> None:
    """Raise unless every mask sits on the reference grid.

    A resampled or differently-oriented mask would silently misposition the
    cut, so the engine refuses to work with one.
    """
    problems = [
        message for message in (
            geometry_mismatch(reference, mask, name)
            for name, mask in masks.items()
        ) if message
    ]
    if problems:
        raise ValueError("; ".join(problems))


# ------------------------------------------------------------------ resampling
def resample_volume(volume: MedicalVolume, spacing_scale: float = 1.0,
                    nearest: bool = True) -> MedicalVolume:
    """Resample a volume to coarser/finer spacing, keeping the geometry valid.

    Size, spacing, origin and direction are all updated by SimpleITK, so the
    result still covers the same anatomy in the same patient frame. Binary
    labels must use `nearest` (a blurred 0.4 is not a label); scalar images
    such as distance maps use linear.
    """
    if spacing_scale <= 0:
        raise ValueError("spacing_scale must be positive")

    image = sitk.GetImageFromArray(np.asarray(volume.voxel_data))
    image.SetSpacing(tuple(float(s) for s in volume.spacing))
    image.SetOrigin(tuple(float(o) for o in volume.origin))
    image.SetDirection(tuple(float(d) for d in volume.direction))

    new_size = [max(1, int(round(size / spacing_scale)))
                for size in image.GetSize()]
    new_spacing = tuple(s * spacing_scale for s in image.GetSpacing())
    interpolator = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear

    # Identity transform with the original origin and direction: the output
    # grid covers the same anatomy with fewer, larger voxels.
    resampled = sitk.Resample(
        image,
        new_size,
        transform=sitk.Transform(),
        interpolator=interpolator,
        outputOrigin=image.GetOrigin(),
        outputSpacing=new_spacing,
        outputDirection=image.GetDirection(),
        defaultPixelValue=0.0,
        outputPixelType=image.GetPixelID(),
    )

    return MedicalVolume(
        voxel_data=sitk.GetArrayFromImage(resampled),
        spacing=resampled.GetSpacing(),
        origin=resampled.GetOrigin(),
        direction=resampled.GetDirection(),
        metadata=volume.metadata,
    )


def resampled_geometry(volume: MedicalVolume, spacing_scale: float) -> MedicalVolume:
    """The grid `resample_volume` would produce, without resampling any data.

    Only the geometry is meaningful here - `voxel_data` is a placeholder of
    the right shape - which is what makes it useful for scalar maps that are
    computed channel by channel on one shared grid.
    """
    if spacing_scale <= 0:
        raise ValueError("spacing_scale must be positive")

    new_spacing = tuple(float(s) * spacing_scale for s in volume.spacing)
    new_shape = tuple(max(1, int(round(size / spacing_scale)))
                      for size in volume.voxel_data.shape)

    return MedicalVolume(
        voxel_data=np.zeros(new_shape, dtype=np.float32),
        spacing=new_spacing,
        origin=volume.origin,
        direction=volume.direction,
        metadata=volume.metadata,
    )


def sample_nearest(volume: MedicalVolume, values_zyx, points):
    """Read `values_zyx` at the nearest voxel to each stacked patient point.

    Nearest voxel and never an interpolation: a label cannot be averaged, and a
    distance map is by definition one value per voxel, so inventing a value
    between two of them would report a measurement the map never made.

    Returns `(values, inside)`, both shaped like `points[:-1]`. Off-grid points
    are clamped onto the grid so the read never fails; `inside` says which
    readings are real.
    """
    index = np.rint(volume.patient_to_voxel(np.asarray(points, dtype=float)))
    values = np.asarray(values_zyx)
    shape = np.asarray(values.shape[::-1], dtype=int)      # (X, Y, Z) of the array
    index = index.astype(int)
    inside = np.all((index >= 0) & (index < shape), axis=-1)
    index = np.clip(index, 0, shape - 1)

    return (values[index[..., 2], index[..., 1], index[..., 0]], inside)


def with_voxel_data(volume: MedicalVolume, voxel_data) -> MedicalVolume:
    """A volume with `volume`'s geometry but new voxel data.

    Used for resection outputs: the masks stay on the CT grid and the input
    segmentation is never modified in place.
    """
    return MedicalVolume(
        voxel_data=np.asarray(voxel_data),
        spacing=volume.spacing,
        origin=volume.origin,
        direction=volume.direction,
        metadata=volume.metadata,
    )


def cropped_volume(volume: MedicalVolume, bbox: BoundingBox) -> MedicalVolume:
    """The part of `volume` inside `bbox`, with the origin moved with it.

    A crop is only valid if its geometry says where those voxels really are;
    forgetting the origin shift is how a distance map ends up measured from
    the wrong place.
    """
    z0, z1, y0, y1, x0, x1 = bbox
    return MedicalVolume(
        voxel_data=crop_to_bbox(volume.voxel_data, bbox),
        spacing=volume.spacing,
        origin=volume.voxel_to_patient((x0, y0, z0)),
        direction=volume.direction,
        metadata=volume.metadata,
    )
