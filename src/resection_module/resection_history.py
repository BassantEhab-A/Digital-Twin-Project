"""The resections the user has accepted, in the order they were made.

An accepted operation never edits a mask. The plan is the *list* of cuts, and
the liver the next cut sees is derived from the original by taking away what
every accepted cut removed - which is what makes undo, redo and reset states of
the data rather than promises, and what lets a plan be written down, read back
and re-run on the same numbers.

Nothing here is Qt. The GUI asks for `remaining()` before a preview and
`operations` after one, and the engine turns the cropped arrays into masks on
the case grid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.resection_module.cutting_plane import Cut, liver_bounding_box
from src.resection_module.geometry import crop_to_bbox, place_in_bbox
from src.resection_module.resection_geometry import cut_from_parameters


@dataclass(frozen=True)
class ResectionOperation:
    """One accepted cut, and the result the user agreed to take it."""

    cut: Cut
    result: object

    @property
    def label(self) -> str:
        return self.cut.label


class ResectionHistory:
    """The accepted operations of one liver, with a redo stack beside them."""

    def __init__(self, ct_volume, liver_mask):
        self._ct_volume = ct_volume
        self._liver = np.asarray(liver_mask) > 0
        self._box = liver_bounding_box(self._liver)
        self._operations: list[ResectionOperation] = []
        self._undone: list[ResectionOperation] = []

    # ------------------------------------------------------------------ the plan
    @property
    def ct_volume(self):
        return self._ct_volume

    @property
    def original_liver(self) -> np.ndarray:
        """The mask every operation is measured against, never modified."""
        return self._liver

    @property
    def box(self):
        """The liver's bounding box: the crop every operation is evaluated in."""
        return self._box

    @property
    def operations(self) -> tuple[ResectionOperation, ...]:
        return tuple(self._operations)

    @property
    def cuts(self) -> tuple[Cut, ...]:
        return tuple(operation.cut for operation in self._operations)

    @property
    def count(self) -> int:
        return len(self._operations)

    @property
    def can_undo(self) -> bool:
        return bool(self._operations)

    @property
    def can_redo(self) -> bool:
        return bool(self._undone)

    # ---------------------------------------------------------------- edits
    def accept(self, cut: Cut, result) -> ResectionOperation:
        """Add the operation the user confirmed; the masks are left alone."""
        operation = ResectionOperation(cut=cut, result=result)
        self._operations.append(operation)
        # A new cut after an undo is a new branch: what was undone no longer
        # leads anywhere the plan can go back to.
        self._undone.clear()
        return operation

    def undo(self) -> ResectionOperation | None:
        """Take the last accepted operation out of the plan."""
        if not self._operations:
            return None
        operation = self._operations.pop()
        self._undone.append(operation)
        return operation

    def redo(self) -> ResectionOperation | None:
        """Put back the operation `undo` took out, newest undone first."""
        if not self._undone:
            return None
        operation = self._undone.pop()
        self._operations.append(operation)
        return operation

    def reset(self) -> None:
        """Back to the original liver: no operations, and nothing to redo."""
        self._operations.clear()
        self._undone.clear()

    # ---------------------------------------------------------------- derived
    def liver_crop(self) -> np.ndarray:
        """The original liver, inside the box every operation is evaluated in."""
        return crop_to_bbox(self._liver, self._box) > 0

    def removed_crop(self) -> np.ndarray:
        """Everything the accepted plan takes, as cropped booleans."""
        taken = np.zeros(self.liver_crop().shape, dtype=bool)
        for cut in self.cuts:
            taken |= np.asarray(cut.removes(self._ct_volume, self._box)) > 0
        return taken

    def remaining_crop(self) -> np.ndarray:
        """The liver the next cut divides: the original, minus the accepted plan."""
        return self.liver_crop() & ~self.removed_crop()

    def state_crops(self) -> tuple[np.ndarray, np.ndarray]:
        """(what the plan took, what the plan left) of the original liver."""
        taken = self.removed_crop()
        liver = self.liver_crop()
        return liver & taken, liver & ~taken

    def remaining_mask(self) -> np.ndarray:
        """`remaining_crop()` back on the case grid: the liver the next cut divides."""
        return self._on_case_grid(self.remaining_crop())

    def state_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """The whole plan as two masks on the case grid, for the viewer to draw."""
        taken, left = self.state_crops()
        return self._on_case_grid(taken), self._on_case_grid(left)

    def _on_case_grid(self, crop: np.ndarray) -> np.ndarray:
        return place_in_bbox(crop.astype(np.uint8), self._box,
                             self._liver.shape) > 0

    # ---------------------------------------------------------------- reporting
    def parameters(self) -> list[dict]:
        """The plan as numbers: every accepted cut, in order."""
        return [cut.parameters() for cut in self.cuts]

    @classmethod
    def from_parameters(cls, ct_volume, liver_mask, parameters) -> "ResectionHistory":
        """A history rebuilt from a written plan, ready to re-measure.

        The operations arrive without their results: what they produced is
        recomputed from the masks, which is the point - a report that cannot be
        re-run is a record of a claim, not of a plan.
        """
        history = cls(ct_volume, liver_mask)
        for entry in parameters:
            history.accept(cut_from_parameters(entry), None)
        return history
