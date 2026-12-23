"""Split one venous mask (hepatic veins + IVC + other veins) into its parts.

The IVC is followed from slice to slice as a roughly vertical tube:

  1. Centre line. In every axial slice the centres of the widest inscribed
     circles are candidates. Dynamic programming picks one per slice so that
     the tube is wide, moves little between slices and stays outside the liver.
     It ends where the drawn IVC ends.
  2. Cross-section. Where the vessel around the centre is one rounded shape,
     all of it is IVC ("clean" slice). Where a branch merges, the outline is
     interpolated between the nearest clean slices above and below.
  3. What is left is split into connected pieces. Pieces lying mostly inside
     the liver are hepatic veins; the others (renal, adrenal, iliac veins...)
     are reported as other veins, never as hepatic outflow.
  4. Hepatic roots: the places where hepatic vein voxels touch the IVC. They are
     located to within about the width of the joining vein, and two veins with
     a common opening give one root.

Arrays are (Z, Y, X); root coordinates are LPS mm. Geometric rules, no
learning: the result must be reviewed visually. Research use only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from src.core.medical_volume import MedicalVolume
from src.mesh_module.surface import index_to_world_matrix

_FULL = np.ones((3, 3, 3), bool)
# A lone IVC section is nearly convex; one with a merging branch is not.
MIN_SOLIDITY = 0.95
# Largest sideways move of the IVC between two slices (about its own width).
MAX_STEP_MM = 20.0
_FACES = ndimage.generate_binary_structure(3, 1)


@dataclass
class VenousSplit:
    hepatic_vein: MedicalVolume
    ivc: MedicalVolume
    other_veins: MedicalVolume
    root_labels: MedicalVolume          # contact voxels: 1 = first root, 2 = second, ...
    roots: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _candidates(mask2d, liver2d, pixel_mm, limit=12):
    """(row, col, radius mm, in liver) of the widest inscribed circles of a slice."""
    dist = ndimage.distance_transform_edt(np.pad(mask2d, 1), sampling=pixel_mm)[1:-1, 1:-1]
    peak = (dist == ndimage.maximum_filter(dist, size=5)) & (dist >= 1.5)
    rows, cols = np.nonzero(peak)
    order = np.argsort(-dist[rows, cols])[:limit]
    return [(r, c, dist[r, c], bool(liver2d[r, c])) for r, c in zip(rows[order], cols[order])]


def _trace_ivc(veins, liver, spacing_zyx):
    """{slice: (row, col, radius mm)} along the IVC."""
    pixel = spacing_zyx[1:]
    slices = {z: c for z in range(veins.shape[0])
              if (c := _candidates(veins[z], liver[z], pixel))}
    if not slices:
        return {}
    # longest run of consecutive slices that contain a vessel
    runs = np.split(np.array(sorted(slices)),
                    np.nonzero(np.diff(sorted(slices)) > 1)[0] + 1)
    run = max(runs, key=len)

    score, back = None, []
    for z in run:
        here = np.array([(r * pixel[0], c * pixel[1]) for r, c, _, _ in slices[z]])
        gain = np.array([radius * (0.3 if inside else 1.0) for _, _, radius, inside in slices[z]])
        if score is None:
            score, previous = gain, here
            back.append(None)
            continue
        step = np.linalg.norm(here[:, None] - previous[None], axis=2)
        total = score[None] - step
        best = total.argmax(axis=1)
        back.append(best)
        score, previous = gain + total[np.arange(len(here)), best], here
    path, k = {}, int(score.argmax())
    for z, links in zip(run[::-1], back[::-1]):
        path[int(z)] = slices[z][k][:3]
        if links is not None:
            k = int(links[k])
    path = dict(sorted(path.items()))

    # If the drawn IVC ends, the path jumps to some hepatic branch. The IVC
    # itself cannot: keep only the widest uninterrupted stretch.
    zs = np.array(list(path))
    points = np.array(list(path.values()))
    jump = np.linalg.norm(np.diff(points[:, :2], axis=0) * pixel, axis=1)
    pieces = np.split(np.arange(len(zs)), np.nonzero(jump > MAX_STEP_MM)[0] + 1)
    keep = max(pieces, key=lambda i: points[i, 2].sum())
    return {int(z): path[int(z)] for z in zs[keep]}


def _solidity(section) -> float:
    """Pixels of the shape / pixels inside its convex outline (1 = convex)."""
    pixels = np.argwhere(section)
    if len(pixels) < 4 or np.ptp(pixels, axis=0).min() == 0:
        return 1.0
    low, high = pixels.min(axis=0), pixels.max(axis=0) + 1
    grid = np.stack(np.mgrid[low[0]:high[0], low[1]:high[1]], axis=-1).reshape(-1, 2)
    planes = ConvexHull(pixels).equations
    inside = (grid @ planes[:, :2].T + planes[:, 2] <= 1e-6).all(axis=1)
    return len(pixels) / max(int(inside.sum()), len(pixels))


def _is_compact(section, row, col, radius, pixel_mm) -> bool:
    """One rounded vessel, as opposed to a vessel with a branch merging into it."""
    reach = np.hypot(*((np.argwhere(section) - (row, col)) * pixel_mm).T).max()
    return reach <= 2.3 * radius and _solidity(section) >= MIN_SOLIDITY


def _signed_distance(shape2d, pixel_mm):
    inside = ndimage.distance_transform_edt(shape2d, sampling=pixel_mm)
    outside = ndimage.distance_transform_edt(~shape2d, sampling=pixel_mm)
    return inside - outside


def _segment_ivc(veins, path, spacing_zyx):
    """IVC mask and the list of slices where its outline was interpolated."""
    pixel = spacing_zyx[1:]
    sections, clean = {}, {}
    for z, (row, col, radius) in path.items():
        labels, _ = ndimage.label(veins[z])
        sections[z] = labels == labels[row, col]
        if _is_compact(sections[z], row, col, radius, pixel):
            clean[z] = sections[z]
    if not clean:
        raise ValueError("The IVC could not be told apart from its branches in any slice.")

    ivc = np.zeros_like(veins)
    clean_z = np.array(sorted(clean))
    interpolated = []
    for z, (row, col, _) in path.items():
        if z in clean:
            ivc[z] = clean[z]
            continue
        interpolated.append(z)
        below, above = clean_z[clean_z < z], clean_z[clean_z > z]
        near = ([below[-1]] if len(below) else []) + ([above[0]] if len(above) else [])
        weights = [1.0] if len(near) == 1 else [near[1] - z, z - near[0]]
        shape = np.zeros(veins.shape[1:])
        for reference, weight in zip(near, weights):
            shape += weight / sum(weights) * _signed_distance(clean[int(reference)], pixel)
        # 1 pixel of tolerance, so that no thin shell of IVC wall is left over
        ivc[z] = sections[z] & (shape > -1.01 * max(pixel))
    return ivc, interpolated


def _find_roots(hepatic, ivc, affine, spacing_zyx, min_diameter_mm, merge_mm=5.0):
    """Contact patches between hepatic veins and the IVC, largest first.

    Returns the root descriptions and an array labelling their voxels 1, 2, ...
    """
    pieces, _ = ndimage.label(hepatic, _FULL)
    labels, _ = ndimage.label(hepatic & ndimage.binary_dilation(ivc, _FACES), _FULL)
    patches = []                                  # [vein piece, voxels (n, 3)]
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        voxels = np.argwhere(labels[box] == index) + [s.start for s in box]
        piece = pieces[tuple(voxels[0])]
        # one short vein can touch the IVC in two spots: that is one root
        for patch in patches:
            gap = (patch[1].mean(axis=0) - voxels.mean(axis=0)) * spacing_zyx
            if patch[0] == piece and np.linalg.norm(gap) < merge_mm:
                patch[1] = np.concatenate([patch[1], voxels])
                break
        else:
            patches.append([piece, voxels])

    face_mm2 = float(np.prod(spacing_zyx)) ** (2.0 / 3.0)     # mean voxel face
    roots, root_labels = [], np.zeros(hepatic.shape, np.uint8)
    for _, voxels in sorted(patches, key=lambda p: -len(p[1])):
        diameter = 2.0 * np.sqrt(len(voxels) * face_mm2 / np.pi)
        if diameter < min_diameter_mm:
            continue
        # the contact patch is curved: report its voxel nearest to the mean
        offset = (voxels - voxels.mean(axis=0)) * spacing_zyx
        zyx = voxels[np.einsum("ij,ij->i", offset, offset).argmin()]
        world = affine[:3, :3] @ zyx[::-1] + affine[:3, 3]
        root_labels[tuple(voxels.T)] = len(roots) + 1
        roots.append(dict(voxel_zyx=[int(v) for v in zyx],
                          point_lps=[round(float(v), 2) for v in world],
                          contact_voxels=len(voxels),
                          contact_diameter_mm=round(float(diameter), 1)))
    return roots, root_labels


def split_venous_system(venous: MedicalVolume, liver: MedicalVolume,
                        min_root_diameter_mm: float = 3.0,
                        min_piece_ml: float = 0.05) -> VenousSplit:
    """Separate hepatic veins from the IVC. Raises ValueError if it cannot."""
    if not venous.geometry_matches(liver):
        raise ValueError("The venous mask and the liver mask are not on the same grid.")
    veins, in_liver = venous.voxel_data > 0, liver.voxel_data > 0
    if not veins.any() or not in_liver.any():
        raise ValueError("The venous mask or the liver mask is empty.")
    affine = index_to_world_matrix(venous.spacing, venous.origin, venous.direction)
    slice_axis = affine[:3, 2] / np.linalg.norm(affine[:3, 2])
    if abs(slice_axis[2]) < 0.85:
        raise ValueError("Axial slices are required to follow the IVC.")
    spacing = np.asarray(venous.spacing_zyx, float)
    voxel_ml = float(np.prod(spacing)) / 1000.0

    path = _trace_ivc(veins, in_liver, spacing)
    if len(path) * spacing[0] < 40.0:
        raise ValueError("No vessel long enough to be the IVC was found.")
    ivc, interpolated = _segment_ivc(veins, path, spacing)

    labels, n = ndimage.label(veins & ~ivc, _FULL)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    inside = np.bincount(labels.ravel(), weights=in_liver.ravel(), minlength=n + 1)
    keep = (sizes * voxel_ml >= min_piece_ml) & (inside >= 0.5 * sizes)
    keep[0] = False
    hepatic = keep[labels]
    other = veins & ~ivc & ~hepatic
    if not hepatic.any():
        raise ValueError("No hepatic vein was found inside the liver.")

    roots, root_labels = _find_roots(hepatic, ivc, affine, spacing, min_root_diameter_mm)
    joined, m = ndimage.label(hepatic, _FULL)
    touching = np.unique(joined[hepatic & ndimage.binary_dilation(ivc, _FACES)])
    connected = np.isin(joined, touching[touching > 0]).sum()

    def volume(mask):
        return MedicalVolume(np.asarray(mask, np.uint8), venous.spacing, venous.origin,
                             venous.direction)

    stats = dict(
        venous_ml=float(veins.sum()) * voxel_ml, ivc_ml=float(ivc.sum()) * voxel_ml,
        hepatic_vein_ml=float(hepatic.sum()) * voxel_ml,
        other_veins_ml=float(other.sum()) * voxel_ml,
        hepatic_vein_pieces=int(m),
        hepatic_vein_connected_to_ivc_percent=100.0 * float(connected) / float(hepatic.sum()),
        ivc_slices=len(path), ivc_slices_interpolated=len(interpolated),
        ivc_in_liver_percent=100.0 * float((ivc & in_liver).sum()) / float(ivc.sum()),
    )
    return VenousSplit(volume(hepatic), volume(ivc), volume(other), volume(root_labels),
                       roots, stats)
