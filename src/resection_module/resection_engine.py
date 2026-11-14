"""The resection engine - coordinates one case (plan §3.1).

It owns the anatomical masks, turns a cut into a structured result and keeps
the distance maps that every measurement in the case shares. It knows nothing
about Qt: the GUI asks it for a preview, then decides whether to confirm it.
"""
from __future__ import annotations

import numpy as np

from src.core.medical_volume import MedicalVolume
from src.core.resection_result import ResectionResult
from src.resection_module.cutting_plane import (
    Cut,
    CuttingPlane,
    liver_centre_mm,
    mask_diagonal_mm,
    partition_liver,
)
from src.resection_module.distance_maps import DEFAULT_MARGIN_MM, compute_distance_maps
from src.resection_module.resection_history import ResectionHistory
from src.resection_module.resection_volumetry import (
    conservation_problems,
    measure_plan,
    measure_resection,
    plan_problems,
    volume_cm3,
)
from src.resection_module.resectogram import DEFAULT_PIXEL_MM, build_resectogram
from src.resection_module.geometry import (
    BoundingBox,
    crop_to_bbox,
    place_in_bbox,
    require_aligned_masks,
    with_voxel_data,
)
from src.resection_module.safety_margin import (
    margin_violation_warnings,
    structure_margins,
)

LIVER_KEY = "liver"


class ResectionEngine:
    """Plan virtual resections of one liver against one CT."""

    def __init__(self, ct_volume: MedicalVolume, masks: dict,
                 liver_key: str = LIVER_KEY):
        if ct_volume is None:
            raise ValueError("A CT volume is required before a resection can be planned")

        masks = dict(masks)
        require_aligned_masks(ct_volume, masks)

        liver = masks.get(liver_key)
        if liver is None or not np.any(liver.voxel_data):
            raise ValueError(
                f"No '{liver_key}' mask in this case - run segmentation first.")

        self.ct_volume = ct_volume
        self.masks = masks
        self.liver_key = liver_key
        self.history = ResectionHistory(ct_volume, liver.voxel_data)
        self._distance_maps = None
        self._distance_maps_settings = None

    @property
    def confirmed_result(self) -> ResectionResult | None:
        """The last accepted operation, or None while nothing is committed."""
        return self.history.operations[-1].result if self.history.count else None

    @property
    def liver_mask(self) -> MedicalVolume:
        return self.masks[self.liver_key]

    @property
    def liver_centre_mm(self) -> np.ndarray:
        """Where the cutting plane starts: the middle of the liver."""
        return liver_centre_mm(self.ct_volume, self.liver_mask.voxel_data)

    def plane_offset_limit_mm(self) -> float:
        """Half the liver's bounding-box diagonal, in mm.

        The plane pivots on the liver centre, and every voxel of the liver is
        within this distance of it - so a plane pushed further out than this
        cannot touch the organ, and the position slider has no reason to go
        there.
        """
        return 0.5 * mask_diagonal_mm(self.ct_volume, self.liver_mask.voxel_data)

    # ------------------------------------------------------------------ planning
    def suggest_plane(self, axis: str = "axial", offset_mm: float = 0.0) -> CuttingPlane:
        """A starting plane through the middle of the liver."""
        return CuttingPlane.through_liver_centre(
            self.ct_volume, self.liver_mask.voxel_data, axis=axis,
            offset_mm=offset_mm)

    def plan(self, cut: Cut, margin_mm: float = 0.0) -> ResectionResult:
        """Divide the liver by `cut`, measure it and describe the result.

        The liver this cut sees is what the accepted operations left, so a plan
        of several steps is a sequence of real divisions rather than several
        independent first cuts (§2.3). With nothing accepted it is the original
        mask, and the numbers mean the same thing they always did.

        With `margin_mm` the result also carries the band of liver the cut
        leaves at risk and how close each mapped structure comes to the surface
        (plan §8.1).

        Calling this again with a moved cut is a fresh preview: the original
        mask is untouched, so previews are cheap to repeat and never stack up.
        """
        base = self.history.remaining_mask()
        box = self.history.box
        resected, remaining, _ = partition_liver(self.ct_volume, base, cut, bbox=box)

        result = ResectionResult(
            resected=self._on_case_grid(resected, box),
            remaining=self._on_case_grid(remaining, box),
            cut_label=cut.label,
            cut_parameters=cut.parameters(),
            cut=cut,
        )
        result.measurements = measure_resection(self.ct_volume, base, result)
        result.measurements["accepted_operations"] = self.history.count
        taken, left = self.history.state_masks()
        result.measurements.update(measure_plan(
            self.ct_volume, self.liver_mask.voxel_data,
            taken | (result.resected.voxel_data > 0),
            result.remaining.voxel_data > 0))
        # The plan block already contains the cut being previewed, so it counts
        # one operation more than the plan holds; the panel says which it shows.
        result.measurements["plan_operations"] = self.history.count + 1
        if margin_mm > 0:
            self._add_margin(result, cut, box, float(margin_mm))

        # The picture of the cut face travels with the plan, so the pane, the
        # report and the 3D rim all describe the one computation the worker just
        # did. It reads this case's distance maps, which is why a first preview
        # pays for building them and every later one does not.
        result.resectogram = self.resectogram(cut, margin_mm)

        result.warnings.extend(self._partition_warnings(result, base))
        result.warnings.extend(conservation_problems(result.measurements))
        result.warnings.extend(plan_problems(result.measurements))
        result.warnings.extend(result.partition_problems(base))
        result.warnings.extend(margin_violation_warnings(result.structure_margins))
        return result

    def _add_margin(self, result, cut: Cut, box: BoundingBox, margin_mm) -> None:
        """Attach the at-risk band and the structure distances to a result."""
        liver_crop = crop_to_bbox(self.history.remaining_mask(), box) > 0
        band = cut.margin_band(self.ct_volume, box, margin_mm) & liver_crop
        result.margin_band = self._on_case_grid(band, box)
        result.measurements["safety_margin_mm"] = float(margin_mm)
        result.measurements["margin_band_cm3"] = volume_cm3(
            band, self.ct_volume.spacing)

        maps = self.distance_maps(margin_mm=max(margin_mm, DEFAULT_MARGIN_MM))
        result.structure_margins = structure_margins(maps, cut, margin_mm)

    def confirm(self, result: ResectionResult) -> ResectionResult:
        """Add the previewed cut to the plan the user has accepted.

        The result keeps its numbers as that step made them; the plan as a
        whole is what `accepted_state` reports.
        """
        result.confirmed = True
        self.history.accept(result.cut, result)
        return result

    def cancel(self) -> None:
        """Take the accepted plan back to the original liver.

        A preview that was never confirmed is not this method's to discard: it
        lives in the GUI, and the masks were never changed anyway.
        """
        self.history.reset()

    def undo(self) -> object | None:
        """Step back one accepted operation; None when there is nothing to undo."""
        return self.history.undo()

    def redo(self) -> object | None:
        """Step forward into what `undo` took back; None when there is nothing."""
        return self.history.redo()

    def accepted_state(self) -> ResectionResult | None:
        """The liver as the accepted plan leaves it, or None while the plan is empty.

        This is what the viewer draws once a cut is confirmed, and what undo,
        redo and reset show: the cumulative specimen and remnant, measured
        against the original organ (§2.3).
        """
        if not self.history.count:
            return None

        taken, left = self.history.state_masks()
        result = ResectionResult(
            resected=with_voxel_data(self.ct_volume, taken.astype(np.uint8)),
            remaining=with_voxel_data(self.ct_volume, left.astype(np.uint8)),
            cut_label=f"Plan of {self.history.count} "
                      f"{'operation' if self.history.count == 1 else 'operations'}",
            cut_parameters={"operations": self.history.parameters()},
        )
        # These operations are the ones the user agreed to take, so a report
        # written from this state says so instead of looking like a preview.
        result.confirmed = True
        result.measurements = measure_resection(
            self.ct_volume, self.liver_mask.voxel_data, result)
        result.measurements["accepted_operations"] = self.history.count
        result.measurements["plan_operations"] = self.history.count
        result.measurements.update(measure_plan(
            self.ct_volume, self.liver_mask.voxel_data, taken, left))
        result.warnings.extend(conservation_problems(result.measurements))
        result.warnings.extend(plan_problems(result.measurements))
        return result

    # ------------------------------------------------------------------ distance
    def resectogram(self, cut: Cut, margin_mm: float = 0.0,
                    pixel_mm: float = DEFAULT_PIXEL_MM):
        """The cut surface unrolled into a 2D picture (plan Stage 6).

        Shares this case's distance maps with the margin band, so the resectogram
        and the 3D rim cannot disagree about how close a vessel is.
        """
        maps = self.distance_maps(margin_mm=max(margin_mm, DEFAULT_MARGIN_MM))
        return build_resectogram(cut, self.ct_volume, self.masks, maps,
                                 margin_mm=margin_mm, pixel_mm=pixel_mm)

    def distance_maps(self, margin_mm: float = DEFAULT_MARGIN_MM,
                      spacing_scale: float = 1.0):
        """Signed distance maps for this case, recomputed only when asked for.

        The maps do not depend on the cut, so moving the plane around does not
        invalidate them; changing the margin or the resolution does.
        """
        settings = (float(margin_mm), float(spacing_scale))
        if self._distance_maps is None or self._distance_maps_settings != settings:
            self._distance_maps = compute_distance_maps(
                self.ct_volume, self.masks,
                margin_mm=margin_mm, spacing_scale=spacing_scale)
            self._distance_maps_settings = settings
        return self._distance_maps

    # ------------------------------------------------------------------ helpers
    def _on_case_grid(self, cropped_mask, box: BoundingBox) -> MedicalVolume:
        """Put a cropped binary result back onto the full CT grid."""
        full = place_in_bbox(cropped_mask.astype(np.uint8), box,
                             self.ct_volume.voxel_data.shape)
        return with_voxel_data(self.ct_volume, full)

    def _partition_warnings(self, result: ResectionResult, liver) -> list:
        """Plain-language notes about a degenerate cut.

        A liver with no voxels in it is not the cut's fault: the accepted plan
        already took the organ, so that is what the note says, and the two
        ordinary messages would only point at the wrong thing.
        """
        if not np.any(liver):
            return ["The accepted plan left no liver for this cut to divide."]

        warnings = []
        if result.resected_voxels == 0:
            warnings.append("This cut removes no liver - the surface misses the organ.")
        if result.remaining_voxels == 0:
            warnings.append("No liver remains after this cut.")
        return warnings
