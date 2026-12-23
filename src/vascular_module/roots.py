"""Where blood enters the portal tree and where it leaves the hepatic trees."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from src.vascular_module.skeleton import FULL
from src.vascular_module.tree import adjacency

TRUNK_MM = 20.0             # portal trunk kept upstream of the hilar bifurcation
IVC_REACH_MM = 3.0          # a vein this close to the IVC mask is taken to join it
MIN_ROOT_DIAMETER_MM = 3.0


def _order(around, start):
    """Voxels from `start` outwards, and the predecessor of each."""
    before, order = {start: None}, [start]
    for voxel in order:
        for other in around.get(voxel, []):
            if other != before[voxel]:
                before[other] = voxel
                order.append(other)
    return order, before


def is_confluence(trunk_diameter_mm: float, upstream_diameters_mm: list) -> bool:
    """Whether a junction met while walking up the portal trunk ends the trunk.

    trunk_diameter_mm     : trunk diameter at the junction
    upstream_diameters_mm : diameters of the vessels arriving there (two or more)

    True : the root is placed here, and the vessels arriving are left out.
    False: the walk goes on along the widest of them.
    """
    # TODO(human): tell the splenic / mesenteric confluence from a small
    # tributary. Until then every junction ends the trunk.
    return True


def _diameter_beyond(piece, around, junction, neighbour) -> float:
    """Diameter of a vessel where it has left the lumen of the junction."""
    previous, voxel = junction, neighbour
    while (len(around[voxel]) == 2
           and np.linalg.norm(piece.mm[voxel] - piece.mm[junction]) <= piece.radius[junction]):
        a, b = around[voxel]
        previous, voxel = voxel, (b if a == previous else a)
    return 2.0 * float(piece.radius[voxel])


def find_portal_root(piece, links, in_liver, trunk_mm=TRUNK_MM) -> int:
    """Skeleton voxel of the main portal trunk at the hilum.

    Cutting a tree at any link gives two sides. The trunk is the link that best
    separates the liver from the rest: the side it feeds has the largest
    (voxels inside - voxels outside the liver). From there the root is moved
    upstream along the trunk, up to `trunk_mm` or the confluence.
    """
    if not in_liver.any():
        raise ValueError("The portal vein never enters the liver mask.")
    around = adjacency(links)
    if not around:
        return 0
    order, before = _order(around, next(iter(around)))
    gain = np.where(in_liver, 1, -1)
    below = gain.copy()                          # sum over the subtree of each voxel
    for voxel in reversed(order[1:]):
        below[before[voxel]] += below[voxel]
    total = int(below[order[0]])

    best, previous, voxel = total, None, None
    for v in order[1:]:
        for score, near, far in ((below[v], v, before[v]), (total - below[v], before[v], v)):
            if score > best:
                best, previous, voxel = score, near, far
    if voxel is None:
        # nothing outside the liver: the trunk is the widest end (Murray's law)
        ends = [v for v in around if len(around[v]) == 1]
        return max(ends, key=lambda v: piece.radius[v])
    walked = 0.0
    while walked < trunk_mm:
        ahead = [v for v in around[voxel] if v != previous]
        if not ahead:
            break
        widths = [_diameter_beyond(piece, around, voxel, v) for v in ahead]
        if len(ahead) > 1 and is_confluence(2.0 * float(piece.radius[voxel]), widths):
            break
        following = ahead[int(np.argmax(widths))]
        walked += float(np.linalg.norm(piece.mm[following] - piece.mm[voxel]))
        previous, voxel = voxel, following
    return int(voxel)


def drop_upstream(piece, links, root, in_liver):
    """Remove what lies upstream of a portal root (splenic, mesenteric veins).

    A side of the root that runs mostly outside the liver brings blood to the
    root and is not one of its branches. Returns (links kept, description of
    each side removed).
    """
    around = adjacency(links)
    removed, voxels_removed = [], set()
    for neighbour in around.get(root, []):
        voxels, stack = {neighbour}, [(neighbour, root)]
        length = inside = 0.0
        while stack:
            voxel, previous = stack.pop()
            step = float(np.linalg.norm(piece.mm[voxel] - piece.mm[previous]))
            length += step
            inside += step * bool(in_liver[voxel])
            for other in around[voxel]:
                if other != previous:
                    voxels.add(other)
                    stack.append((other, voxel))
        if inside < 0.5 * length:
            voxels_removed |= voxels
            removed.append(dict(length_mm=round(length, 1), in_liver_mm=round(inside, 1)))
    if len(removed) == len(around.get(root, [])):
        raise ValueError("The portal root has no branch running into the liver.")
    kept = [pair for pair in np.asarray(links).tolist() if not voxels_removed & set(pair)]
    return np.array(kept, int).reshape(-1, 2), removed


def ivc_contacts(vein, ivc, spacing_zyx):
    """(label volume of the vein openings into the IVC: 1, 2, ...; openings too small).

    An opening is a patch of vein within reach of the IVC. It is sized by its
    area (volume / depth), not by its thickness: hepatic veins are flattened
    where they enter the IVC.
    """
    contacts = np.zeros(vein.shape, np.int32)
    if not ivc.any():
        return contacts, 0
    spacing = np.asarray(spacing_zyx, float)
    reach = max(IVC_REACH_MM, float(spacing.max()))
    margin = np.ceil(reach / spacing).astype(int) + 1
    box = tuple(slice(max(s.start - m, 0), s.stop + m)
                for s, m in zip(ndimage.find_objects(ivc.astype(np.uint8))[0], margin))
    gap = ndimage.distance_transform_edt(~ivc[box], sampling=spacing)
    labels, count = ndimage.label(vein[box] & (gap <= reach), FULL)
    accepted = 0
    for patch in range(1, count + 1):
        here = labels == patch
        depth = max(reach - float(gap[here].min()), float(spacing.max()))
        area = float(here.sum()) * float(np.prod(spacing)) / depth
        if 2.0 * np.sqrt(area / np.pi) >= MIN_ROOT_DIAMETER_MM:
            accepted += 1
            contacts[box][here] = accepted
    return contacts, count - accepted
