"""Safety margin - plan Stage 5 and §8.1.

"How close does this cut come to that structure?" is one question with two
halves: the distance from every voxel to the cutting surface (every `Cut` can
answer that, flat or not) and the set of voxels that belong to a structure
(which is what the distance maps already rasterise around the liver).

The numbers are planning measurements, not a safety verdict: a 12 mm margin on a
mask that missed a microscopic extension means nothing (plan §5.3, §8.2).
"""
from __future__ import annotations

import numpy as np

from src.resection_module.cutting_plane import Cut
from src.resection_module.distance_maps import CHANNEL_LABELS, CHANNEL_PARENCHYMA
from src.resection_module.geometry import grid_box


def structure_margins(maps, cut: Cut, margin_mm: float) -> list:
    """Distance from each mapped structure to the cutting surface.

    Structures the surface runs through report 0 mm. The answer is limited by
    the map's own voxel size - a distance to the surface can never be finer
    than the grid it is sampled on - which is reported so a 0.3 mm figure
    cannot be read as a measurement that accurate.

    The liver parenchyma is left out: it is the organ being cut, so its
    "distance to the cut" is always zero and says nothing.
    """
    geometry = maps.geometry
    box = grid_box(geometry.voxel_data.shape)
    distance_to_surface = np.abs(cut.signed_distance_mm(geometry, box))

    report = []
    for channel in maps.channel_names:
        if channel == CHANNEL_PARENCHYMA:
            continue
        inside_structure = maps.distances(channel) <= 0.0
        if not inside_structure.any():
            continue
        nearest = float(distance_to_surface[inside_structure].min())
        report.append({
            "structure": CHANNEL_LABELS[channel],
            "channel": channel,
            "distance_mm": nearest,
            "resolution_mm": float(min(geometry.spacing)),
            "margin_mm": float(margin_mm),
            "within_margin": nearest < float(margin_mm),
        })
    return sorted(report, key=lambda entry: entry["distance_mm"])


def margin_violation_warnings(report) -> list:
    """One plain sentence per structure the margin does not cover.

    The margin travels with the report: a warning can then never quote a
    different figure from the one the measurement was made against.
    """
    return [
        f"{entry['structure']} is {entry['distance_mm']:.1f} mm from the cut "
        f"surface, inside the {entry['margin_mm']:.1f} mm margin."
        for entry in report if entry["within_margin"]
    ]
