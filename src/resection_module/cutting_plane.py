"""Cutting geometry - plan Stage 3.

A cut answers exactly one question: which liver voxels does this operation
take away? It never edits the input masks and never touches the GUI, so the
same cut can be previewed, measured, exported and re-run later.

The convention for every cut here: voxels on the positive side of the cutting
surface are the specimen (removed), the rest of the liver is the remnant.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from src.core.medical_volume import MedicalVolume
from src.resection_module.distance_maps import signed_maurer_distance_mm
from src.resection_module.geometry import (
    BoundingBox,
    affine_values,
    axis_affine,
    bounding_box,
    crop_to_bbox,
    cropped_volume,
    with_voxel_data,
)

# Axis-aligned cutting directions, named the way the plan names them.
AXIS_NORMALS = {
    "axial": (0.0, 0.0, 1.0),      # cut across the superior-inferior axis
    "coronal": (0.0, 1.0, 0.0),    # front to back
    "sagittal": (1.0, 0.0, 0.0),   # left to right
}


class Cut(ABC):
    """Anything that can divide the liver into specimen and remnant."""

    @property
    @abstractmethod
    def label(self) -> str:
        """Short name shown in the UI and written to the report."""

    @abstractmethod
    def removes(self, volume: MedicalVolume, bbox: BoundingBox) -> np.ndarray:
        """Boolean (Z, Y, X) array of the voxels inside `bbox` that are removed."""

    @abstractmethod
    def parameters(self) -> dict:
        """Everything needed to reproduce this cut, in patient millimetres."""

    @abstractmethod
    def frame(self) -> tuple:
        """`(point, normal)`, patient mm, the surface is unrolled along.

        Every method here is a plane or something built on one, and the
        resectogram needs to know which direction to look from. A surface with
        more than one crossing along that direction - the wall of an island -
        is drawn where the tool first meets tissue.
        """

    def signed_distance_mm(self, volume: MedicalVolume,
                           bbox: BoundingBox) -> np.ndarray:
        """Signed distance from the cutting surface, mm; positive = specimen.

        A flat or graph-like surface answers this exactly (see CuttingPlane and
        BezierCut). For any other surface the distance is taken from the ported
        Maurer map of the region this cut removes, whose boundary IS the cutting
        surface - so the margin band and the resectogram work the same way for
        every method.
        """
        removed = self.removes(volume, bbox)
        crop = cropped_volume(volume, bbox)
        distance = signed_maurer_distance_mm(with_voxel_data(crop, removed))
        return -distance.astype(np.float32)

    def margin_band(self, volume: MedicalVolume, bbox: BoundingBox,
                    margin_mm: float) -> np.ndarray:
        """Voxels within `margin_mm` of the surface, on either side of it.

        This is the safety-margin visualisation of plan §8.1: the rim of tissue
        that the cut leaves behind (and takes away) closer than the margin.
        """
        return np.abs(self.signed_distance_mm(volume, bbox)) <= float(margin_mm)


def unit(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    length = np.linalg.norm(array)
    if not np.isfinite(length) or length < 1e-9:
        raise ValueError(f"Direction {tuple(vector)} has no length")
    return array / length


def in_plane_axes(normal) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane, deterministic for any normal.

    The resectogram and the curved cuts both need a local (u, v) frame; picking
    the patient axis furthest from the normal keeps the frame stable while the
    user rotates the plane.
    """
    normal = unit(normal)
    helper = np.eye(3)[int(np.argmin(np.abs(normal)))]
    u = unit(helper - normal * np.dot(helper, normal))
    v = np.cross(normal, u)
    return u, v


def tilt_angles(normal) -> tuple[str, dict[str, float]]:
    """The anatomical axis and tilt angles, in degrees, that rebuild this normal.

    The inverse of the control rig: a plane is built by rotating an axis normal
    about X, then Y, then Z, so a normal has an exact expression back whenever
    it leans on some anatomical axis by a non-negative dot product - and the
    axis it leans on most always reaches at least 1/sqrt(3), unless it leans
    away from all three at once. ValueError says the rig cannot describe the
    normal, rather than returning angles for a different plane.
    """
    n = unit(normal)
    dots = {name: float(n @ np.asarray(axis)) for name, axis in AXIS_NORMALS.items()}
    axis = max(dots, key=dots.get)
    if dots[axis] < 0.0:
        raise ValueError("the normal leans away from every anatomical axis")

    clamped = np.clip(n, -1.0, 1.0)
    if axis == "axial":      # n = (cos gx sin gy, -sin gx, cos gx cos gy)
        angles = {"X": float(np.degrees(np.arcsin(-clamped[1]))),
                  "Y": float(np.degrees(np.arctan2(clamped[0], clamped[2]))),
                  "Z": 0.0}
    elif axis == "coronal":  # n = (-cos gx sin gz, cos gx cos gz, sin gx)
        angles = {"X": float(np.degrees(np.arcsin(clamped[2]))),
                  "Y": 0.0,
                  "Z": float(np.degrees(np.arctan2(-clamped[0], clamped[1])))}
    else:                    # sagittal: n = (cos gy cos gz, cos gy sin gz, -sin gy)
        angles = {"X": 0.0,
                  "Y": float(np.degrees(np.arcsin(-clamped[2]))),
                  "Z": float(np.degrees(np.arctan2(clamped[1], clamped[0])))}
    return axis, angles


@dataclass(frozen=True)
class CuttingPlane(Cut):
    """An infinite plane through `point` with the given `normal` (patient mm).

    The normal is stored normalised: it is a direction, and a length here would
    silently scale every signed distance.
    """

    point: tuple
    normal: tuple

    def __post_init__(self):
        point = np.asarray(self.point, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError(f"Plane point must be 3 finite numbers, got {self.point}")
        # Plain Python floats: they end up in JSON reports and in VTK points.
        object.__setattr__(self, "point", tuple(float(v) for v in point))
        object.__setattr__(self, "normal", tuple(float(v) for v in unit(self.normal)))

    @property
    def label(self) -> str:
        return "Flat plane"

    # ------------------------------------------------------------------ maths
    @property
    def normal_array(self) -> np.ndarray:
        return np.asarray(self.normal, dtype=float)

    def frame(self) -> tuple:
        return self.point, self.normal

    def signed_distance_mm(self, volume: MedicalVolume,
                           bbox: BoundingBox) -> np.ndarray:
        """Signed distance of every voxel centre in `bbox` from the plane.

        Positive on the side the normal points to - the specimen side. `d(x) =
        (x - point) . normal` is affine in the voxel index, so the whole box is
        evaluated with three 1-D arrays.
        """
        affine = axis_affine(volume, self.normal_array, self.point)
        return affine_values(affine, bbox)

    # ------------------------------------------------------------------ cut API
    def removes(self, volume: MedicalVolume, bbox: BoundingBox) -> np.ndarray:
        return self.signed_distance_mm(volume, bbox) > 0.0

    def parameters(self) -> dict:
        return {
            "method": "plane",
            "point_mm": [float(v) for v in self.point],
            "normal": [float(v) for v in self.normal],
        }

    @classmethod
    def from_parameters(cls, parameters: dict) -> "CuttingPlane":
        return cls(point=parameters["point_mm"], normal=parameters["normal"])

    # ------------------------------------------------------------------ editing
    def translated(self, distance_mm: float) -> "CuttingPlane":
        """Move the plane along its normal; positive removes more tissue."""
        return CuttingPlane(
            point=np.asarray(self.point, dtype=float)
                  + self.normal_array * float(distance_mm),
            normal=self.normal,
        )

    def flipped(self) -> "CuttingPlane":
        """The same plane taking the other side: the normal, reversed."""
        return CuttingPlane(point=self.point, normal=-self.normal_array)

    def rotated(self, axis, angle_deg: float) -> "CuttingPlane":
        """Turn the plane about its own point, around a patient-space axis."""
        axis = unit(axis)
        angle = np.deg2rad(float(angle_deg))
        cosine, sine = np.cos(angle), np.sin(angle)
        cross = np.cross(axis, self.normal_array)
        rotated = (self.normal_array * cosine
                   + cross * sine
                   + axis * np.dot(axis, self.normal_array) * (1.0 - cosine))
        return CuttingPlane(point=self.point, normal=rotated)

    def offset_from_origin(self, volume: MedicalVolume) -> float:
        """Signed distance from the volume origin to the plane, in millimetres."""
        return float((np.asarray(volume.origin, dtype=float)
                      - np.asarray(self.point, dtype=float)) @ self.normal_array)

    # ------------------------------------------------------------------ presets
    @classmethod
    def through_liver_centre(cls, volume: MedicalVolume, liver_mask,
                             axis: str = "axial", offset_mm: float = 0.0,
                             normal: tuple | None = None) -> "CuttingPlane":
        """A plane centred on the liver, optionally tilted by an axis normal.

        `axis` picks a starting orientation from AXIS_NORMALS; `offset_mm`
        slides it along the normal so the user starts from a visible cut
        instead of a zero-thickness one.
        """
        point = liver_centre_mm(volume, liver_mask)

        if normal is None:
            try:
                normal = AXIS_NORMALS[axis]
            except KeyError:
                raise ValueError(
                    f"Unknown cutting axis '{axis}'; expected one of "
                    f"{', '.join(AXIS_NORMALS)}") from None

        plane = CuttingPlane(point=point, normal=normal)
        return plane.translated(offset_mm) if offset_mm else plane


def liver_bounding_box(liver_mask, margin_voxels: int = 0) -> BoundingBox:
    """Convenience wrapper: the box the engine works in."""
    box = bounding_box(liver_mask, margin_voxels)
    if box is None:
        raise ValueError("The liver mask is empty - there is nothing to cut")
    return box


def liver_centre_mm(volume: MedicalVolume, liver_mask) -> np.ndarray:
    """Patient mm position of the centre of the liver's bounding box."""
    z0, z1, y0, y1, x0, x1 = liver_bounding_box(liver_mask)
    # +1 on each axis: the box is inclusive, so the far face is index + 1.
    return volume.voxel_to_patient(
        ((x0 + x1 + 1) / 2.0, (y0 + y1 + 1) / 2.0, (z0 + z1 + 1) / 2.0))


def _box_corners_mm(volume: MedicalVolume, box: BoundingBox) -> np.ndarray:
    """The eight patient-mm corners of an inclusive voxel box."""
    z0, z1, y0, y1, x0, x1 = box
    return volume.voxel_to_patient(np.array(
        [(x, y, z) for x in (x0, x1 + 1) for y in (y0, y1 + 1) for z in (z0, z1 + 1)],
        dtype=float,
    ))


def mask_diagonal_mm(volume: MedicalVolume, mask_zyx) -> float:
    """Longest distance across the mask's bounding box, in millimetres."""
    corners = _box_corners_mm(volume, liver_bounding_box(mask_zyx))
    extent = corners.max(axis=0) - corners.min(axis=0)
    return float(np.linalg.norm(extent))


def projection_range_mm(volume: MedicalVolume, mask_zyx, normal) -> tuple:
    """(closest, furthest) signed distance of the mask's box along `normal`.

    The bounding box corners bound every voxel of the mask, so this is exact
    and costs eight transformations - enough to size a plane-position control
    in millimetres instead of guessing a range.
    """
    projections = _box_corners_mm(volume, liver_bounding_box(mask_zyx)) @ unit(normal)
    return float(projections.min()), float(projections.max())


def partition_liver(volume: MedicalVolume, liver_mask, cut: Cut, bbox=None):
    """Split the liver by a cut: (resected, remaining, bbox), as cropped arrays.

    Both halves come from the ORIGINAL mask, so they are disjoint by
    construction and their union is exactly the liver.

    `bbox` pins the crop. A plan of several operations keeps the box of the
    whole liver so that the distance maps, the margin rim and the resectogram
    describe the same region step after step; without it each cut would measure
    from the box of whatever was left.
    """
    box = liver_bounding_box(liver_mask) if bbox is None else bbox
    liver_crop = crop_to_bbox(liver_mask, box) > 0
    removed = cut.removes(volume, box)

    resected = liver_crop & removed
    remaining = liver_crop & ~removed
    return resected, remaining, box
