"""One connected vessel piece -> isotropic mask -> skeleton -> loop-free voxel tree.

Positions are (z, y, x). "mm" arrays are distances along the array axes from
voxel (0, 0, 0) of the CT; Piece.to_lps turns them into patient coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

FULL = np.ones((3, 3, 3), bool)               # 26-neighbourhood
_PAD = 2                                      # background voxels around a piece


@dataclass
class Piece:
    """Skeleton of one connected vessel piece."""
    mm: np.ndarray                # (n, 3) skeleton voxel positions, zyx mm
    radius: np.ndarray            # (n,) distance to the vessel wall, mm
    mask: np.ndarray              # the piece on the isotropic grid, 0.0 / 1.0
    start: np.ndarray             # zyx mm of isotropic voxel (0, 0, 0)
    iso: float                    # isotropic spacing, mm

    def inside(self, points_mm) -> np.ndarray:
        """Whether points (..., 3) lie in the vessel, with a sub-voxel wall."""
        index = np.moveaxis((np.asarray(points_mm) - self.start) / self.iso, -1, 0)
        return ndimage.map_coordinates(self.mask, index, order=1) >= 0.5

    def section_diameter(self, point, tangent, inscribed) -> float:
        """Diameter of the circle with the area of the cross-section at `point`.

        The section is the connected region around the point in the plane
        perpendicular to the vessel. It is limited to 2.5 inscribed radii, so
        that a touching vessel is not counted in full.
        """
        u = np.cross(tangent, np.eye(3)[np.abs(tangent).argmin()])
        u /= np.linalg.norm(u)
        v = np.cross(tangent, u)
        step = 0.5 * self.iso
        reach = int(np.ceil((2.5 * inscribed + self.iso) / step))
        a, b = np.mgrid[-reach:reach + 1, -reach:reach + 1] * step
        section = self.inside(point + a[..., None] * u + b[..., None] * v)
        section &= a ** 2 + b ** 2 <= (reach * step) ** 2
        labels, _ = ndimage.label(section)
        centre = labels[reach, reach]
        if centre == 0:                        # thinner than the grid resolves
            return 2.0 * float(inscribed)
        return 2.0 * float(np.sqrt((labels == centre).sum() * step ** 2 / np.pi))

    def nearest(self, point_mm) -> int:
        return int(np.linalg.norm(self.mm - point_mm, axis=1).argmin())


def _sample(array, index, axis):
    """Linear interpolation of `array` at fractional indices along one axis."""
    low = np.clip(np.floor(index).astype(int), 0, array.shape[axis] - 2)
    shape = [1, 1, 1]
    shape[axis] = -1
    weight = (index - low).reshape(shape).astype(np.float32)
    return (np.take(array, low, axis) * (1 - weight) + np.take(array, low + 1, axis) * weight)


def resample_isotropic(piece, spacing_zyx, iso):
    """Shape-based interpolation of a binary piece onto `iso` mm cubes.

    The signed distance to the wall is interpolated, not the 0/1 mask, so an
    oblique vessel does not become a staircase between thick slices. `iso` must
    not exceed the finest spacing. Interpolation can still break a vessel one
    voxel thin; the original voxels are then put back: those that vanished, then
    all thin parts, then everything, until the piece is in one piece again.
    """
    spacing = np.asarray(spacing_zyx, float)
    signed = (ndimage.distance_transform_edt(piece, sampling=spacing)
              - ndimage.distance_transform_edt(~piece, sampling=spacing)).astype(np.float32)
    index = [np.arange(int(np.ceil((n - 1) * s / iso - 1e-6)) + 1) * iso / s
             for n, s in zip(piece.shape, spacing)]
    index = [np.minimum(i, n - 1) for i, n in zip(index, piece.shape)]
    for axis in range(3):
        signed = _sample(signed, index[axis], axis)
    mask = signed > 0

    nearest = [np.rint(i).astype(int) for i in index]
    kept = np.zeros_like(piece)                    # CT voxels still represented
    kept[tuple(n[v] for n, v in zip(nearest, np.nonzero(mask)))] = True
    thin = piece & ~ndimage.binary_opening(piece)
    for original in (piece & ~kept, thin, piece):
        mask |= original[np.ix_(*nearest)]
        if ndimage.label(mask, FULL)[1] == 1:
            break
    # a vessel is solid: an internal cavity would turn the skeleton into a shell
    return ndimage.binary_fill_holes(mask)


def skeletonise(piece, corner, spacing_zyx, iso) -> Piece:
    """`piece`: cropped mask of one component; `corner`: its first voxel in the CT."""
    spacing = np.asarray(spacing_zyx, float)
    mask = resample_isotropic(np.pad(piece, _PAD), spacing, iso)
    mask = np.pad(mask, 1)
    start = (np.asarray(corner, float) - _PAD) * spacing - iso
    # Thinning keeps one voxel per component at least, and its connectivity.
    voxels = np.argwhere(skeletonize(mask, method="lee"))
    # Wall distance where it is needed only: to the nearest voxel just outside.
    outside = np.argwhere(ndimage.binary_dilation(mask) & ~mask)
    radius = cKDTree(outside).query(voxels)[0] * iso
    return Piece(mm=start + voxels * iso, radius=radius,
                 mask=mask.astype(np.float32), start=start, iso=iso)


def voxel_links(piece: Piece) -> np.ndarray:
    """Pairs of touching skeleton voxels, without redundant diagonals.

    A diagonal is redundant when the two voxels are already joined through a
    common neighbour by two shorter links; it would be a fake triangular loop.
    """
    if len(piece.mm) < 2:
        return np.empty((0, 2), int)
    pairs = cKDTree(piece.mm).query_pairs(1.8 * piece.iso, output_type="ndarray")
    length = np.linalg.norm(piece.mm[pairs[:, 0]] - piece.mm[pairs[:, 1]], axis=1)
    neighbours = [{} for _ in piece.mm]
    for (a, b), d in zip(pairs.tolist(), length.tolist()):
        neighbours[a][b] = neighbours[b][a] = d
    keep = [not any(neighbours[a][c] < d - 1e-6 and neighbours[b][c] < d - 1e-6
                    for c in neighbours[a].keys() & neighbours[b].keys())
            for (a, b), d in zip(pairs.tolist(), length.tolist())]
    return pairs[keep]


def extend_tips(piece: Piece, links) -> np.ndarray:
    """Lengthen every free end to the centre of its last inscribed sphere.

    Thinning erodes a vessel from its end as well as from its sides, so the
    skeleton stops short by up to a radius. Each end is continued straight on;
    it stops one radius before the wall. New voxels are added to `piece`;
    returns the links including theirs.
    """
    if not len(links):
        return links
    around = {}
    for a, b in links.tolist():
        around.setdefault(a, []).append(b)
        around.setdefault(b, []).append(a)
    points, radii, added = [], [], []
    count = len(piece.mm)
    for tip in [v for v, near in around.items() if len(near) == 1]:
        radius = float(piece.radius[tip])
        path = [tip, around[tip][0]]
        while len(around[path[-1]]) == 2 and len(path) * piece.iso < max(radius, 4 * piece.iso):
            a, b = around[path[-1]]
            path.append(b if a == path[-2] else a)
        forward = piece.mm[tip] - piece.mm[path[-1]]
        forward /= np.linalg.norm(forward)
        steps = np.arange(1, int(np.ceil(3.0 * radius / piece.iso)) + 1) * piece.iso
        inside = piece.inside(piece.mm[tip] + steps[:, None] * forward)
        wall = steps[inside.argmin()] if not inside.all() else steps[-1]
        previous = tip
        for step in steps[steps <= wall - radius]:
            points.append(piece.mm[tip] + step * forward)
            radii.append(radius)
            added.append((previous, count))
            previous, count = count, count + 1
    if added:
        piece.mm = np.concatenate([piece.mm, points])
        piece.radius = np.concatenate([piece.radius, radii])
        links = np.concatenate([links, added])
    return links


def break_loops(piece: Piece, links, roots=()):
    """Maximum spanning tree: every loop is opened at its thinnest link.

    All `roots` are first tied to one virtual node. Two roots of the same piece
    then form a loop as well, and are separated at the thinnest link between
    them. Returns (links kept, loops cut, root separations).
    """
    n = len(piece.mm)
    if not len(links):
        return links, [], []
    thinnest = piece.radius[links].min(axis=1)
    length = np.linalg.norm(piece.mm[links[:, 0]] - piece.mm[links[:, 1]], axis=1)
    order = np.lexsort((length, -thinnest))            # widest first, then shortest
    rank = np.empty(len(links))
    rank[order] = np.arange(2, len(links) + 2)         # virtual links have rank 1
    row = np.r_[links[:, 0], np.full(len(roots), n)]
    col = np.r_[links[:, 1], np.asarray(roots, int)]
    tree = minimum_spanning_tree(coo_matrix((np.r_[rank, np.ones(len(roots))], (row, col)),
                                            shape=(n + 1, n + 1))).tocoo()
    kept = np.isin(rank, tree.data[tree.data > 1])

    start = n if len(roots) else 0
    _, before = breadth_first_order(tree, start, directed=False)
    loops, separations = [], []
    for a, b in links[~kept].tolist():
        path = _path(before, a, b)
        cut = dict(point_mm=piece.mm[[a, b]].mean(axis=0),
                   diameter_mm=2.0 * float(piece.radius[[a, b]].min()))
        if n in path:
            separations.append(cut)
        elif len(path) > 4:                            # smaller: one voxel cluster
            closed = piece.mm[path + [path[0]]]
            cut["loop_length_mm"] = float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())
            loops.append(cut)
    return links[kept], loops, separations


def _path(before, a, b) -> list:
    """Nodes from a to b along a tree given by its predecessor array."""
    up = [a]
    while before[up[-1]] >= 0:
        up.append(int(before[up[-1]]))
    position = {node: i for i, node in enumerate(up)}
    down = [b]
    while down[-1] not in position:
        down.append(int(before[down[-1]]))
    return up[:position[down[-1]]] + down[::-1]
