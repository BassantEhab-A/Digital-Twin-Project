"""Volumetry and FLR - plan Stage 4.

Volumes are counted from voxels, never from the displayed meshes: a
marching-cubes surface is smoothed and its enclosed volume depends on how the
isosurface interpolates the mask, while `N * Sx * Sy * Sz` is exactly the
tissue the mask claims (plan §5.3).

Both halves are cut out of the same liver mask, so the numbers must add up to
the millimetre. `conservation_problems` keeps that promise visible: if a future
cut ever resamples or dilates, the check says so instead of the sum silently
drifting.
"""
from __future__ import annotations

import numpy as np

MM3_PER_CM3 = 1000.0


def volume_cm3(mask, spacing_xyz) -> float:
    """Physical volume of a binary mask: voxels x voxel volume, in cm³."""
    voxel_mm3 = float(np.prod(spacing_xyz))
    return float(np.count_nonzero(mask)) * voxel_mm3 / MM3_PER_CM3


def measure_resection(ct_volume, liver_mask, result) -> dict:
    """Total / resected / remaining volumes and the FLR percentage.

    `flr_percent` is the share of the *whole* liver that stays behind. It is an
    anatomical estimate; it says nothing by itself about whether the remnant
    works (plan §5.3).
    """
    spacing = ct_volume.spacing
    total = volume_cm3(liver_mask, spacing)
    resected = volume_cm3(result.resected.voxel_data, spacing)
    remaining = volume_cm3(result.remaining.voxel_data, spacing)

    # Tissue the plan already took away leaves nothing to divide by, and a
    # percentage of an empty liver is not a measurement: the shares report 0 and
    # the engine says in words what the empty remnant means.
    percent_of_liver = 100.0 / total if total else 0.0

    return {
        "voxel_mm3": float(np.prod(spacing)),
        "total_liver_cm3": total,
        "resected_cm3": resected,
        "remaining_cm3": remaining,
        "resected_percent": resected * percent_of_liver,
        "flr_percent": remaining * percent_of_liver,
    }


def conservation_problems(measurements) -> list:
    """Complain when the two halves do not add up to the whole liver.

    The tolerance is one voxel: the counts are integers, so any real gap shows
    up as a whole voxel, and nothing smaller can be a mistake worth reporting.
    """
    parts = measurements["resected_cm3"] + measurements["remaining_cm3"]
    total = measurements["total_liver_cm3"]
    one_voxel_cm3 = measurements["voxel_mm3"] / MM3_PER_CM3

    if abs(parts - total) > one_voxel_cm3:
        return [
            f"Volume is not conserved: {parts:.2f} cm3 in the two halves against "
            f"{total:.2f} cm3 of liver."
        ]
    return []


def measure_plan(ct_volume, original_liver, taken, left) -> dict:
    """What the whole plan adds up to, measured against the liver it started from.

    A preview measures the tissue its own cut sees, which after an accepted
    operation is only what was left. FLR is defined on the organ the patient
    came with, so the plan needs its own numbers next to the step's.
    """
    spacing = ct_volume.spacing
    total = volume_cm3(original_liver, spacing)
    remaining = volume_cm3(left, spacing)

    return {
        "original_liver_cm3": total,
        "plan_resected_cm3": volume_cm3(taken, spacing),
        "plan_remaining_cm3": remaining,
        "plan_flr_percent": 100.0 * remaining / total,
    }


def plan_problems(measurements) -> list:
    """The conservation check one level up: every accepted piece plus the remnant."""
    parts = measurements["plan_resected_cm3"] + measurements["plan_remaining_cm3"]
    total = measurements["original_liver_cm3"]
    one_voxel_cm3 = measurements["voxel_mm3"] / MM3_PER_CM3

    if abs(parts - total) > one_voxel_cm3:
        return [
            f"The plan does not account for the whole liver: {parts:.2f} cm3 in the "
            f"accepted pieces and the remnant against {total:.2f} cm3 of liver."
        ]
    return []
