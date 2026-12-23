"""Vascular and tumour analysis of a resection (voxel masks on the CT grid).

For every loaded vessel mask (hepatic vessels, portal/splenic vein, IVC):
  * vessel volume in the removed part and in the remnant
  * transections: vessel voxels on the cut interface (remnant voxels that
    touch a removed voxel through a face), grouped into connected sites.
    Calibre of each site: the local vessel axis is found by PCA of the vessel
    voxels around the site; the vessel volume in a thin slab perpendicular to
    that axis gives the true cross-section area A, and d = 2 sqrt(A / pi).
    This does not depend on the angle of the cut or on voxel anisotropy.
  * newly disconnected vessel: vessel volume that, after removing the
    resected voxels, is no longer connected to the largest vessel piece,
    minus what was already disconnected before the cut (segmentation gaps).
    Hepatic veins are several separate trees, so for them the test is whether
    a vessel still reaches a hepatic root (its junction with the IVC).

Expert masks replace the TotalSegmentator ones, see select_vessels().

For the tumour: removed vs remaining volume, and the smallest distance
from removed tumour to the remnant (resection margin).

Diameters and margins are voxel-based estimates - research use only.
"""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from src.core.geometry import index_to_world_matrix, mask_bbox

VESSEL_KEYS = ("liver_vessels", "portal_vein_and_splenic_vein", "inferior_vena_cava")
EXPERT_KEYS = ("portal_vein", "hepatic_vein")


def select_vessels(masks: dict, import_report: dict | None = None):
    """Choose the vessel masks to analyse so that no vessel is counted twice.

    'liver_vessels' holds portal AND hepatic branches in one mask, so it is
    used only when there is no expert mask at all. Returns (vessel masks,
    flow status); a missing mask means UNKNOWN, never "no vessel".
    """
    usable = {k: m for k, m in masks.items()
              if k in VESSEL_KEYS + EXPERT_KEYS and m is not None and m.voxel_data.any()}
    expert = [k for k in EXPERT_KEYS if k in usable]
    keys = list(expert)
    if not expert:
        keys = [k for k in VESSEL_KEYS if k in usable]
    else:
        if "portal_vein" not in expert and "portal_vein_and_splenic_vein" in usable:
            keys.append("portal_vein_and_splenic_vein")
        if "inferior_vena_cava" in usable:
            keys.append("inferior_vena_cava")

    portal = next((k for k in ("portal_vein", "portal_vein_and_splenic_vein") if k in keys), None)
    inflow = (dict(status="AVAILABLE", source=portal) if portal
              else dict(status="UNKNOWN", reason="No portal vein mask."))
    if "hepatic_vein" in keys:
        outflow = dict(status="AVAILABLE", source="hepatic_vein")
    elif "liver_vessels" in keys:
        outflow = dict(status="UNKNOWN", reason="'liver_vessels' does not separate hepatic "
                                                "veins from portal branches.")
    else:
        reported = (import_report or {}).get("hepatic_outflow", {})
        outflow = dict(status="UNKNOWN",
                       reason=reported.get("reason") or "No hepatic vein mask.")
    return {k: usable[k] for k in keys}, dict(portal_inflow=inflow, hepatic_outflow=outflow)


def _components(binary):
    labels = sitk.GetArrayFromImage(sitk.RelabelComponent(
        sitk.ConnectedComponent(sitk.GetImageFromArray(binary.astype(np.uint8)), False)))
    return labels, np.bincount(labels.ravel())[1:]


def _outside_largest(binary) -> int:
    if not binary.any():
        return 0
    _, sizes = _components(binary)
    return int(sizes[1:].sum())


def _without_root(vessel, roots) -> int:
    """Vessel voxels that are not connected to any root voxel."""
    if not vessel.any():
        return 0
    labels, sizes = _components(vessel)
    rooted = np.unique(labels[roots & vessel])
    return int(sizes.sum() - sizes[rooted - 1].sum())


def _local_calibre(points, centre, spacing, voxel_mm3, start_radius=8.0, max_radius=80.0):
    """Equivalent diameter of the vessel cross-section at `centre` (mm), and its axis."""
    slab = float(np.max(spacing))                     # half-thickness of the slab
    radius = max(start_radius, 3.0 * slab)
    axis = np.array([1.0, 0.0, 0.0])
    diameter = 0.0
    while radius <= max_radius:
        rel = points - centre
        near = rel[np.einsum("ij,ij->i", rel, rel) <= radius ** 2]
        if len(near) < 4:
            return 0.0, axis
        cov = np.cov((near - near.mean(axis=0)).T)
        axis = np.linalg.eigh(cov)[1][:, -1]          # main direction of the vessel
        along = near @ axis
        lateral = np.linalg.norm(near - np.outer(along, axis), axis=1)
        in_slab = (along >= -slab) & (along < slab)     # half-open: exactly 2*slab thick
        if not in_slab.any():
            return 0.0, axis
        area = in_slab.sum() * voxel_mm3 / (2.0 * slab)
        diameter = 2.0 * np.sqrt(area / np.pi)
        # the sphere must be clearly longer than the vessel is wide, or the
        # PCA axis of a short, fat segment is unreliable
        if lateral[in_slab].max() < 0.5 * radius:
            break
        radius *= 1.5                                  # wide vessel: look further out
    return float(diameter), axis


def cut_interface(removed, remnant) -> np.ndarray:
    """Remnant voxels with a removed face-neighbour (the cut face, remnant side)."""
    touch = np.zeros_like(removed)
    for axis in range(3):
        for shift in (1, -1):
            touch |= np.roll(removed, shift, axis=axis)
    # np.roll wraps around: clear the wrapped borders
    for axis in range(3):
        sl = [slice(None)] * 3
        sl[axis] = slice(0, 1)
        touch[tuple(sl)] &= removed[tuple(sl)]
        sl[axis] = slice(-1, None)
        touch[tuple(sl)] &= removed[tuple(sl)]
    return remnant & touch


def analyze_vessels(removed_mask, remnant_mask, vessel_masks: dict, tumor_volume=None,
                    min_site_voxels: int = 3, roots: dict | None = None) -> dict:
    """Vascular + tumour analysis. Masks must be on the same grid.

    roots : {vessel key: label volume, 1..n = the voxels of each root}
    """
    removed = np.asarray(removed_mask.voxel_data) > 0
    remnant = np.asarray(remnant_mask.voxel_data) > 0
    shape = removed.shape
    d = np.asarray(removed_mask.direction, float).reshape(3, 3)
    spacing = np.asarray(removed_mask.spacing, float)
    voxel_mm3 = abs(np.linalg.det(d)) * float(np.prod(spacing))
    voxel_ml = voxel_mm3 / 1000.0
    face_mm2 = voxel_mm3 ** (2.0 / 3.0)            # orientation-averaged face area
    affine = index_to_world_matrix(removed_mask.spacing, removed_mask.origin, removed_mask.direction)

    liver = removed | remnant
    if not liver.any():
        return dict(vessels={}, tumor=None)
    z0, z1, y0, y1, x0, x1 = mask_bbox(liver)
    pad = 3
    sl = np.s_[max(z0 - pad, 0):z1 + pad + 1, max(y0 - pad, 0):y1 + pad + 1,
               max(x0 - pad, 0):x1 + pad + 1]
    offset = np.array([s.start for s in sl])
    rem_c, kept_c = removed[sl], remnant[sl]
    interface = cut_interface(rem_c, kept_c) if rem_c.any() else np.zeros_like(rem_c)

    vessels = {}
    for key, vol in vessel_masks.items():
        if vol is None or vol.voxel_data.shape != shape:
            continue
        v_full = np.asarray(vol.voxel_data) > 0
        if not v_full.any():
            continue
        v = v_full[sl]
        info = dict(
            total_ml=float(v_full.sum()) * voxel_ml,
            in_liver_ml=float((v & (rem_c | kept_c)).sum()) * voxel_ml,
            removed_ml=float((v & rem_c).sum()) * voxel_ml,
            remnant_ml=float((v & kept_c).sum()) * voxel_ml,
        )
        sites = []
        cross = v & interface
        if cross.any():
            v_zyx = np.argwhere(v) + offset
            v_world = v_zyx[:, ::-1] @ affine[:3, :3].T + affine[:3, 3]
            labels, sizes = _components(cross)
            for lab, n in enumerate(sizes, start=1):
                if n < min_site_voxels:
                    continue
                zyx = np.argwhere(labels == lab).mean(axis=0) + offset
                centre = (affine @ np.r_[zyx[::-1], 1.0])[:3]
                area = n * face_mm2
                calibre, axis = _local_calibre(v_world, centre, spacing, voxel_mm3)
                sites.append(dict(voxels=int(n), cut_area_mm2=round(area, 1),
                                  diameter_mm=round(calibre, 1),
                                  axis_lps=[round(float(a), 3) for a in axis],
                                  centre_lps=[round(float(c), 1) for c in centre]))
        sites.sort(key=lambda s: -s["diameter_mm"])
        info["transections"] = sites
        info["n_transections"] = len(sites)
        info["largest_transection_mm"] = sites[0]["diameter_mm"] if sites else 0.0
        root = (roots or {}).get(key)
        if root is not None and root.voxel_data.shape == shape and root.voxel_data.any():
            # whole vessel, not the crop: it may leave the liver before its root
            box = mask_bbox(v_full)
            whole = np.s_[box[0]:box[1] + 1, box[2]:box[3] + 1, box[4]:box[5] + 1]
            tree, label, gone = v_full[whole], root.voxel_data[whole], removed[whole]
            before = _without_root(tree, label > 0)
            after = _without_root(tree & ~gone, label > 0)
            info["roots_total"] = int(np.unique(label[label > 0]).size)
            info["roots_remaining"] = int(np.unique(label[(label > 0) & ~gone]).size)
        else:
            before = _outside_largest(v)
            after = _outside_largest(v & ~rem_c)
        info["newly_disconnected_ml"] = max(after - before, 0) * voxel_ml
        vessels[key] = info

    tumor = None
    if tumor_volume is not None and tumor_volume.voxel_data.shape == shape:
        t_full = np.asarray(tumor_volume.voxel_data) > 0
        if t_full.any():
            t = t_full[sl]
            removed_t, kept_t = t & rem_c, t & kept_c
            margin = None
            if removed_t.any() and kept_c.any():
                img = sitk.GetImageFromArray(kept_c.astype(np.uint8))
                img.SetSpacing(tuple(map(float, removed_mask.spacing)))
                dist = sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(
                    img, insideIsPositive=False, squaredDistance=False, useImageSpacing=True))
                # centre-to-centre distance minus one voxel = wall-to-wall gap
                margin = float(np.min(dist[removed_t])) - float(np.min(spacing))
            tumor = dict(
                total_ml=float(t_full.sum()) * voxel_ml,
                removed_ml=float(removed_t.sum()) * voxel_ml,
                remaining_ml=float(kept_t.sum()) * voxel_ml,
                removed_percent=100.0 * float(removed_t.sum()) / max(float((t & (rem_c | kept_c)).sum()), 1.0),
                fully_removed=not kept_t.any(),
                min_margin_mm=None if margin is None else round(max(margin, 0.0), 1),
            )
    return dict(vessels=vessels, tumor=tumor)
