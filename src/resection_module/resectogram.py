"""The resectogram: the cutting surface unrolled into a 2D picture (plan Stage 6).

A resection surface is the one thing 3D shows worst - the patch facing the camera
hides the rest, and "where does this cut run through the portal vein?" is a
question about the whole face at once. Projecting the surface onto its own
(u, v) axes answers it: one pixel per patch of cut face, labelled with the tissue
it runs through, how far it sits from the nearest mapped structure and whether
that distance is inside the safety margin (plan §2.3).

Pure numpy, so the picture can be measured, exported and tested without a
window; `src.gui.viewer.resectogram_view` is what turns it into colours.

The numbers are planning measurements, not a safety verdict (plan §8.2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.medical_volume import MedicalVolume
from src.core.stuctures import STRUCTURE_BY_KEY
from src.resection_module.cutting_plane import (
    Cut,
    in_plane_axes,
    projection_range_mm,
    unit,
)
from src.resection_module.distance_maps import (
    CHANNEL_LABELS,
    CHANNEL_PARENCHYMA,
    CHANNEL_STRUCTURES,
    LAYER_PRIORITY,
)
from src.resection_module.geometry import grid_box, sample_nearest

# One surface point per this many millimetres. The distance maps are read per
# voxel, so a lattice finer than them would only repeat values.
DEFAULT_PIXEL_MM = 2.0
# The lattice reaches a little past the liver, so a cut that touches the capsule
# is not drawn as if it stopped where the mask stopped, and a column that is
# entirely on one side of the surface still shows that.
PADDING_PIXELS = 1.0

CODE_NOTHING = 0        # this pixel of the surface is not touching liver tissue


@dataclass(frozen=True)
class Layer:
    """One kind of tissue the cut surface can be touching."""

    label: str
    structure: str = ""        # key in src.core.stuctures, "" when nothing was hit


NOTHING_LAYER = Layer("outside the liver")


@dataclass(frozen=True)
class Resectogram:
    """The cut surface as an image: pixel (row, col) is one patch of cut face."""

    cut_label: str
    margin_mm: float
    pixel_mm: float
    u_axis: tuple                 # unit patient direction of increasing column
    v_axis: tuple                 # unit patient direction of increasing row
    normal: tuple                 # the direction the surface was unrolled along
    uv_origin_mm: tuple           # (u, v) projections of the centre of pixel (0, 0)
    crossed: np.ndarray           # (rows, cols) bool: the surface runs through this column
    tissue: np.ndarray            # (rows, cols) index into `layers`, CODE_NOTHING off tissue
    distance_mm: np.ndarray       # (rows, cols) mm to the nearest mapped structure, nan = none
    segment: np.ndarray           # (rows, cols) index into `segment_labels`
    height_mm: np.ndarray         # (rows, cols) mm of the surface along `normal`
    layers: tuple                 # Layer per code (index 0 = nothing)
    segment_labels: tuple         # label per segment code (index 0 = not mapped)

    @property
    def shape(self) -> tuple:
        return self.tissue.shape

    @property
    def on_liver(self) -> np.ndarray:
        """Pixels where the surface actually touches liver tissue."""
        return self.tissue > CODE_NOTHING

    @property
    def outside_liver(self) -> np.ndarray:
        """Pixels of cut face that fall outside the liver mask.

        There is such a thing as too faithful a surface: the part of it the
        segmentation never claimed is drawn, but it cannot be trusted as tissue.
        """
        return self.crossed & ~self.on_liver

    def violated_mask(self) -> np.ndarray:
        """Pixels nearer to a structure than the margin the user asked for.

        Without a margin there is nothing to violate: the distances stay on the
        picture, the claim about them does not.
        """
        if self.margin_mm <= 0:
            return np.zeros(self.shape, dtype=bool)
        return np.less(self.distance_mm, self.margin_mm) & self.on_liver

    def points_mm(self) -> np.ndarray:
        """Patient millimetres of every pixel's surface point, (rows, cols, 3).

        (u, v, normal) is an orthonormal frame, so the projections stored per
        pixel rebuild the point each one was sampled from - which is what lets a
        test check the picture against the maths that made it.
        """
        rows, cols = np.indices(self.shape)
        u, v = self.uv_origin_mm
        return ((u + cols * self.pixel_mm)[..., None] * np.asarray(self.u_axis)
                + (v + rows * self.pixel_mm)[..., None] * np.asarray(self.v_axis)
                + self.height_mm[..., None] * np.asarray(self.normal))

    def point_mm(self, row: int, col: int) -> np.ndarray:
        """Patient millimetres of the surface point drawn at one pixel."""
        return self.points_mm()[row, col]

    def statistics(self) -> dict:
        """What the picture says, as numbers the summary line and the report share."""
        cm2_per_pixel = float(self.pixel_mm) ** 2 / 100.0
        on_liver = self.on_liver

        tissues = _areas(np.bincount(self.tissue.ravel(), minlength=len(self.layers)),
                         [layer.label for layer in self.layers], cm2_per_pixel)
        segments = _areas(
            np.bincount(self.segment.ravel(), minlength=len(self.segment_labels)),
            list(self.segment_labels), cm2_per_pixel)
        distances = self.distance_mm[on_liver]

        return {
            "pixel_mm": float(self.pixel_mm),
            # Projected, not unrolled: a surface tilted away from the frame
            # occupies more tissue than the pixels it covers.
            "projected_surface_cm2": round(float(on_liver.sum()) * cm2_per_pixel, 2),
            "outside_liver_cm2": round(float(self.outside_liver.sum()) * cm2_per_pixel, 2),
            "area_by_tissue_cm2": tissues,
            "area_by_segment_cm2": segments,
            "nearest_structure_mm":
                None if distances.size == 0 or np.all(np.isnan(distances))
                else round(float(np.nanmin(distances)), 2),
            "margin_mm": float(self.margin_mm),
            "at_risk_cm2": round(float(self.violated_mask().sum()) * cm2_per_pixel, 2),
        }


def _areas(counts, labels, cm2_per_pixel) -> dict:
    """Non-zero pixel counts as labelled square centimetres."""
    return {
        labels[code]: round(float(counts[code]) * cm2_per_pixel, 2)
        for code in range(1, len(labels)) if counts[code]
    }


def build_resectogram(cut: Cut, ct_volume: MedicalVolume, masks: dict, maps,
                      margin_mm: float = 0.0,
                      pixel_mm: float = DEFAULT_PIXEL_MM) -> Resectogram:
    """Unroll `cut`'s surface and read the case at every point of it.

    `maps` supplies the distances - the same maps the margin band was cut from,
    so the two can never disagree - and `masks` the segment labels, which are
    categorical and so are sampled from the masks instead of distance-mapped.
    """
    if pixel_mm <= 0:
        raise ValueError("The resectogram needs a positive pixel size")

    liver_key = CHANNEL_STRUCTURES[CHANNEL_PARENCHYMA]
    normal = unit(cut.frame()[1])
    u_axis, v_axis = in_plane_axes(normal)

    lattice = _surface_lattice(cut, ct_volume, masks[liver_key].voxel_data, pixel_mm)
    crossed, index_t = _crossings(cut, lattice)
    points = _points(lattice, index_t)

    tissue, layers, distances = _tissue_at(maps, points, crossed)
    segment, segment_labels = _segments_at(ct_volume, masks, points, crossed)

    return Resectogram(
        cut_label=cut.label,
        margin_mm=float(margin_mm),
        pixel_mm=float(pixel_mm),
        u_axis=tuple(float(v) for v in u_axis),
        v_axis=tuple(float(v) for v in v_axis),
        normal=tuple(float(v) for v in normal),
        uv_origin_mm=tuple(float(points[0, 0] @ axis) for axis in (u_axis, v_axis)),
        crossed=crossed,
        tissue=tissue,
        distance_mm=distances,
        segment=segment,
        height_mm=points @ normal,
        layers=layers,
        segment_labels=segment_labels,
    )


# ------------------------------------------------------------------- the lattice
def _surface_lattice(cut: Cut, ct_volume: MedicalVolume, liver, pixel_mm: float):
    """An isotropic grid whose axes are the surface's own (u, v, normal).

    The lattice is oblique in the patient, but a MedicalVolume carries a
    direction matrix, so `voxel_to_patient` still knows where every sample sits -
    and every cut classifies it with the same affine arithmetic it uses on the CT
    grid.
    """
    _, normal = cut.frame()
    normal = unit(normal)
    u_axis, v_axis = in_plane_axes(normal)

    pad = float(pixel_mm) * PADDING_PIXELS
    low, high = [], []
    for axis, extra in zip((u_axis, v_axis, normal), (pad, pad, 2.0 * pad)):
        lo, hi = projection_range_mm(ct_volume, liver, axis)
        low.append(lo - extra)
        high.append(hi + extra)

    size = [max(1, int(np.ceil((hi - lo) / pixel_mm)))
            for lo, hi in zip(low, high)]                         # (u, v, t)
    # Integer index 0 is the corner of the lattice, so the origin is the corner
    # of the patient box, not the centre of the first sample.
    origin = sum(lo * axis for lo, axis in
                 zip(low, (u_axis, v_axis, normal)))

    return MedicalVolume(
        voxel_data=np.zeros(tuple(size[::-1]), dtype=np.float32),   # (t, v, u)
        spacing=(float(pixel_mm),) * 3,
        origin=tuple(float(v) for v in origin),
        direction=np.stack([u_axis, v_axis, normal], axis=1).ravel().tolist(),
        metadata=ct_volume.metadata,
    )


def _crossings(cut: Cut, lattice: MedicalVolume):
    """Where the surface sits along each column of the lattice.

    The cut's own signed distance says it: a column holding both signs is
    crossed, and the zero between the two voxels is interpolated. A column with
    one sign only misses the surface - outside a spline island, for instance -
    and is reported as not crossed.
    """
    distance = cut.signed_distance_mm(lattice, grid_box(lattice.voxel_data.shape))
    positive = distance > 0.0
    crossed = positive.any(axis=0) & ~positive.all(axis=0)

    above = np.argmax(positive, axis=0)                       # first specimen voxel
    below = np.clip(above - 1, 0, distance.shape[0] - 1)
    d_below = np.take_along_axis(distance, below[None], axis=0)[0]
    d_above = np.take_along_axis(distance, above[None], axis=0)[0]
    between = d_above > d_below
    fraction = np.divide(-d_below, d_above - d_below,
                         out=np.zeros_like(d_below), where=between)

    middle = 0.5 * (distance.shape[0] - 1)
    index_t = np.where(crossed, below + np.clip(fraction, 0.0, 1.0), middle)
    return crossed, index_t


def _points(lattice: MedicalVolume, index_t) -> np.ndarray:
    """Patient mm of the surface point in every column of the lattice.

    +0.5 because an integer index is a voxel corner and the distance was
    sampled at the centre. Columns the surface misses carry a placeholder
    height; `crossed` is what makes them blank.
    """
    rows, cols = np.indices(index_t.shape)                    # (v, u)
    return lattice.voxel_to_patient(
        np.stack([cols + 0.5, rows + 0.5, index_t + 0.5], axis=-1))


# ---------------------------------------------------------------- what it touches
def _tissue_at(maps, points, crossed):
    """Layer code and nearest-structure distance at each crossed surface point.

    A structure the surface sits inside - signed distance <= 0, exactly how the
    margin band counts it - is drawn as transected, and its distance is 0 mm.
    Uncrossed columns are blank: their sample sits in the middle of a column that
    holds no surface at all, so it would describe tissue that is not on the cut.
    """
    layers = [NOTHING_LAYER]
    codes = {}
    for channel in LAYER_PRIORITY:
        if not maps.has(channel):
            continue
        layers.append(Layer(CHANNEL_LABELS[channel], CHANNEL_STRUCTURES[channel]))
        codes[channel] = len(layers) - 1

    tissue = np.full(points.shape[:2], CODE_NOTHING, dtype=np.int16)
    distances = np.full(points.shape[:2], np.nan, dtype=np.float32)

    # LAYER_PRIORITY is weakest first, so the last layer a point sits inside wins.
    for channel, code in codes.items():
        signed = maps.distances_at_points(channel, points)
        if channel != CHANNEL_PARENCHYMA:
            distances = np.where(crossed, np.fmin(distances, np.abs(signed)), np.nan)
        tissue = np.where(crossed & (signed <= 0.0), code, tissue)

    return tissue, tuple(layers), distances


def _segments_at(ct_volume: MedicalVolume, masks: dict, points, crossed):
    """Which Couinaud segment each crossed surface point sits in (0 = none/not mapped)."""
    labels = [""]
    segment = np.zeros(points.shape[:2], dtype=np.int16)
    for key in masks:
        structure = STRUCTURE_BY_KEY[key]
        if structure.group != "couinaud":
            continue
        inside, on_grid = sample_nearest(ct_volume, masks[key].voxel_data > 0, points)
        labels.append(structure.label)
        segment = np.where(crossed & inside & on_grid, len(labels) - 1, segment)
    return segment, tuple(labels)
