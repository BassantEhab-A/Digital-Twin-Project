"""Signed Maurer distance maps - plan Stage 2.

A distance map answers "how far is this voxel from that structure, in
millimetres?", which is what a resection needs in order to talk about safety
margins, tumour exposure and the resectogram.

The convention is the one Slicer-Liver uses: SimpleITK's
SignedMaurerDistanceMap with `insideIsPositive=False`, `squaredDistance=False`
and `useImageSpacing=True`, so a value is signed physical distance - negative
inside the structure, positive outside, in millimetres.

Channels keep Slicer-Liver's order (tumour, parenchyma, hepatic veins, portal
veins) and absent structures are skipped, so any component of the stacked
image must be addressed by name, never by a hard-coded position.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

from src.core.medical_volume import MedicalVolume
from src.resection_module.geometry import (
    BoundingBox,
    bounding_box,
    crop_to_bbox,
    cropped_volume,
    require_aligned_masks,
    resample_volume,
    resampled_geometry,
    sample_nearest,
    with_voxel_data,
    voxels_for_mm,
)

CHANNEL_TUMOR = "tumor"
CHANNEL_PARENCHYMA = "parenchyma"
CHANNEL_HEPATIC_VEINS = "hepatic_veins"
CHANNEL_PORTAL_VEINS = "portal_veins"

# Order matters: it defines the component order of the stacked image.
CHANNEL_ORDER = (CHANNEL_TUMOR, CHANNEL_PARENCHYMA, CHANNEL_HEPATIC_VEINS,
                 CHANNEL_PORTAL_VEINS)

# Weakest first, for anything that paints one layer per channel: a tumour wins
# over the vein it is pushing on, and both win over the parenchyma around them.
LAYER_PRIORITY = (CHANNEL_PARENCHYMA, CHANNEL_HEPATIC_VEINS, CHANNEL_PORTAL_VEINS,
                  CHANNEL_TUMOR)

# channel -> structure key (src.core.stuctures) that supplies it
CHANNEL_STRUCTURES = {
    CHANNEL_TUMOR: "liver_tumor",
    CHANNEL_PARENCHYMA: "liver",
    CHANNEL_HEPATIC_VEINS: "liver_vessels",
    CHANNEL_PORTAL_VEINS: "portal_vein_and_splenic_vein",
}

CHANNEL_LABELS = {
    CHANNEL_TUMOR: "Tumour",
    CHANNEL_PARENCHYMA: "Parenchyma (liver)",
    CHANNEL_HEPATIC_VEINS: "Hepatic veins",
    CHANNEL_PORTAL_VEINS: "Portal veins",
}

# Nothing downstream looks further from the liver than this, and every extra
# millimetre of map is memory and compute time.
DEFAULT_MARGIN_MM = 20.0


def signed_maurer_distance_mm(mask_volume: MedicalVolume) -> np.ndarray:
    """Signed distance in millimetres to the foreground of one mask volume."""
    binary = (np.asarray(mask_volume.voxel_data) != 0).astype(np.uint8)

    image = sitk.GetImageFromArray(binary)
    image.SetSpacing(tuple(float(s) for s in mask_volume.spacing))
    image.SetOrigin(tuple(float(o) for o in mask_volume.origin))
    image.SetDirection(tuple(float(d) for d in mask_volume.direction))

    distance = sitk.SignedMaurerDistanceMap(
        image, insideIsPositive=False, squaredDistance=False, useImageSpacing=True,
    )
    return sitk.GetArrayFromImage(distance).astype(np.float32)


@dataclass(frozen=True)
class DistanceMaps:
    """One signed distance map per available channel, on a shared grid.

    `geometry` is the grid the arrays live on (the liver neighbourhood,
    possibly downsampled) and `bbox` says where that grid sits in the full CT,
    so a map value can always be traced back to a voxel of the case.
    """

    geometry: MedicalVolume
    bbox: BoundingBox
    channels: dict = field(default_factory=dict)   # channel name -> float32 array
    spacing_scale: float = 1.0

    @property
    def channel_names(self) -> tuple:
        """Available channels, in the plan's order."""
        return tuple(name for name in CHANNEL_ORDER if name in self.channels)

    def has(self, channel: str) -> bool:
        return channel in self.channels

    def distances(self, channel: str) -> np.ndarray:
        """Signed millimetre distances of one channel (raises if not available)."""
        try:
            return self.channels[channel]
        except KeyError:
            raise KeyError(
                f"No '{channel}' distance map; available channels: "
                f"{', '.join(self.channel_names) or 'none'}"
            ) from None

    def stack(self) -> np.ndarray:
        """The multi-component image, (channel, Z, Y, X), in CHANNEL_ORDER."""
        names = self.channel_names
        if not names:
            raise ValueError("No channels available to stack")
        return np.stack([self.channels[name] for name in names])

    def crop(self, mask) -> np.ndarray:
        """A full-CT mask restricted to this map's grid."""
        return crop_to_bbox(mask, self.bbox)

    def distance_at_point(self, channel: str, point_xyz) -> float:
        """Signed distance at a patient point, or nan when outside the grid."""
        return float(self.distances_at_points(channel, [point_xyz])[0])

    def distances_at_points(self, channel: str, points) -> np.ndarray:
        """Signed distance at each stacked patient point (nan off the grid).

        This is how the resectogram asks "how far is the tissue here from that
        structure?" at thousands of surface points in one go.
        """
        distances, inside = sample_nearest(
            self.geometry, self.distances(channel), points)
        return np.where(inside, distances, np.nan)

    def within_surface_distance(self, channel: str, threshold_mm: float) -> np.ndarray:
        """Voxels no further than `threshold_mm` from a channel's surface.

        Distance is signed, so voxels inside the structure count as within
        reach; that is the case the surgeon cares about most.
        """
        return np.abs(self.distances(channel)) <= float(threshold_mm)


def compute_distance_maps(ct_volume: MedicalVolume, masks: dict,
                          margin_mm: float = DEFAULT_MARGIN_MM,
                          spacing_scale: float = 1.0) -> DistanceMaps:
    """Distance maps for the channels this case can actually provide.

    The liver is required (it is the object being resected). Absent or empty
    structures are skipped rather than filled with a fake map.

    Maps are computed over the liver plus `margin_mm` instead of the whole
    CT: a float map of a full abdomen is hundreds of megabytes per channel,
    and no resection measurement looks outside the liver neighbourhood.
    `spacing_scale` > 1 trades resolution for that memory when a case is very
    large; the resampling keeps spacing, origin and direction consistent.
    """
    if ct_volume is None or not masks:
        raise ValueError("Distance maps need a CT volume and at least one mask")

    require_aligned_masks(ct_volume, masks)

    liver = masks.get(CHANNEL_STRUCTURES[CHANNEL_PARENCHYMA])
    if liver is None or not np.any(liver.voxel_data):
        raise ValueError("A liver (parenchyma) mask is required to plan a resection")

    bbox = bounding_box(liver.voxel_data,
                        voxels_for_mm(ct_volume.spacing_zyx, margin_mm))
    crop = cropped_volume(ct_volume, bbox)
    grid = (crop if spacing_scale == 1.0
            else resampled_geometry(crop, spacing_scale))

    channels = {}
    for channel in CHANNEL_ORDER:
        mask = masks.get(CHANNEL_STRUCTURES[channel])
        if mask is None or not np.any(mask.voxel_data):
            continue
        cropped_mask = with_voxel_data(crop, crop_to_bbox(mask.voxel_data, bbox))
        if not np.any(cropped_mask.voxel_data):
            continue      # the structure lies outside this neighbourhood
        if spacing_scale != 1.0:
            cropped_mask = resample_volume(cropped_mask, spacing_scale, nearest=True)
        channels[channel] = signed_maurer_distance_mm(cropped_mask)

    return DistanceMaps(geometry=grid, bbox=bbox, channels=channels,
                        spacing_scale=spacing_scale)
