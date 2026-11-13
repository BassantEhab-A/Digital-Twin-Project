"""Structured result of one virtual resection."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.core.medical_volume import MedicalVolume


@dataclass
class ResectionResult:
    """What a cut did to the liver: the two masks plus everything measured.

    `resected` and `remaining` live on the CT grid, so they can be shown over
    the same slices as the original segmentation. The input masks are never
    modified, which is what lets the user move the cut and preview again.
    """

    resected: MedicalVolume          # 1 = specimen
    remaining: MedicalVolume         # 1 = future liver remnant
    cut_label: str = ""
    cut_parameters: dict = field(default_factory=dict)
    measurements: dict = field(default_factory=dict)
    structure_margins: list = field(default_factory=list)
    margin_band: MedicalVolume | None = None   # liver tissue inside the margin
    resectogram: object = None       # the cut face unrolled (plan Stage 6)
    warnings: list = field(default_factory=list)
    confirmed: bool = False
    cut: object = None             # the Cut that made this, kept for the plan history

    @property
    def resected_voxels(self) -> int:
        return int(np.count_nonzero(self.resected.voxel_data))

    @property
    def remaining_voxels(self) -> int:
        return int(np.count_nonzero(self.remaining.voxel_data))

    @property
    def margin_band_voxels(self) -> int:
        return 0 if self.margin_band is None else int(
            np.count_nonzero(self.margin_band.voxel_data))

    def partition_problems(self, liver_mask) -> list:
        """Check the partition against the liver it was cut from.

        Two things must hold (plan §9): the halves never overlap, and together
        they are exactly the liver. Anything else means a bug in the cut or a
        mask that moved underneath it.
        """
        liver = np.asarray(liver_mask) > 0
        resected = np.asarray(self.resected.voxel_data) > 0
        remaining = np.asarray(self.remaining.voxel_data) > 0

        problems = []
        overlap = int(np.count_nonzero(resected & remaining))
        if overlap:
            problems.append(f"{overlap} voxels are both resected and remaining")

        missing = int(np.count_nonzero(liver & ~(resected | remaining)))
        outside = int(np.count_nonzero((resected | remaining) & ~liver))
        if missing:
            problems.append(f"{missing} liver voxels belong to neither half")
        if outside:
            problems.append(f"{outside} removed voxels are outside the liver")

        return problems

    def to_dict(self) -> dict:
        """Serialisable summary - the numbers a report is built from."""
        return {
            "cut": {"label": self.cut_label, "parameters": self.cut_parameters},
            "resected_voxels": self.resected_voxels,
            "remaining_voxels": self.remaining_voxels,
            "margin_band_voxels": self.margin_band_voxels,
            "measurements": self.measurements,
            "structure_margins": list(self.structure_margins),
            "warnings": list(self.warnings),
            "confirmed": self.confirmed,
        }
