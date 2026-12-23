"""Rooted voxel tree reduced to segments: spur pruning and junction merging."""
from __future__ import annotations

import numpy as np

from src.vascular_module.skeleton import Piece


def adjacency(links) -> dict:
    around = {}
    for a, b in np.asarray(links).tolist():
        around.setdefault(a, []).append(b)
        around.setdefault(b, []).append(a)
    return around


class SegmentTree:
    """Segments between roots, bifurcations and endpoints (skeleton voxel numbers).

    parent[node]   = (parent node, voxels from the parent to the node, both included)
    children[node] = nodes at the far end of the segments leaving it
    """

    def __init__(self, piece: Piece, links, roots):
        self.piece, self.roots = piece, list(roots)
        self.parent, self.children = {}, {r: [] for r in self.roots}
        around = adjacency(links)
        stack = [(r, n) for r in self.roots for n in around.get(r, [])]
        while stack:
            start, voxel = stack.pop()
            path = [start, voxel]
            while len(around[path[-1]]) == 2:
                a, b = around[path[-1]]
                path.append(b if a == path[-2] else a)
            end = path[-1]
            self.parent[end] = (start, path)
            self.children[start].append(end)
            self.children[end] = []
            stack.extend((end, n) for n in around[end] if n != path[-2])

    def length(self, node) -> float:
        points = self.piece.mm[self.parent[node][1]]
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    def links(self) -> np.ndarray:
        pairs = [pair for _, path in self.parent.values() for pair in zip(path[:-1], path[1:])]
        return np.array(pairs, int).reshape(-1, 2)

    def protrusion(self, leaf) -> float:
        """How far an end branch sticks out of the wall of its parent vessel, mm.

        The skeleton branch starts on the parent's axis, one parent radius
        inside the wall, and stops one own radius before its tip.
        """
        start = self.parent[leaf][0]
        radius = self.piece.radius
        return self.length(leaf) + float(radius[leaf]) - float(radius[start])

    def prune(self, min_branch_mm: float) -> int:
        """Remove spurs one at a time, shortest first; return how many.

        One at a time, because removing a spur joins two segments into one,
        which can turn a short piece into the end of a long vessel.
        """
        removed = 0
        while True:
            spurs = [(p, leaf) for leaf, (start, _) in self.parent.items()
                     if not self.children[leaf] and len(self.children[start]) > 1
                     and (p := self.protrusion(leaf)) < min_branch_mm]
            if not spurs:
                return removed
            leaf = min(spurs)[1]
            start = self.parent.pop(leaf)[0]
            del self.children[leaf]
            self.children[start].remove(leaf)
            if len(self.children[start]) == 1 and start not in self.roots:
                self._dissolve(start)
            removed += 1

    def merge_junctions(self, resolution_mm: float) -> None:
        """Join bifurcations closer than the image can tell apart."""
        while True:
            close = [(d, n) for n, (start, _) in self.parent.items()
                     if self.children[n] and start not in self.roots
                     and (d := self.length(n)) < resolution_mm]
            if not close:
                return
            self._dissolve(min(close)[1])

    def _dissolve(self, node) -> None:
        """Remove an inner node; its children continue from its parent."""
        start, path = self.parent.pop(node)
        self.children[start].remove(node)
        for child in self.children.pop(node):
            self.parent[child] = (start, path[:-1] + self.parent[child][1])
            self.children[start].append(child)
