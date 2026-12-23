"""Vessel mask -> VascularGraph. No Qt. Research use only.

Steps: connected pieces -> isotropic resampling -> skeleton -> loops opened ->
roots -> spurs pruned -> segments measured. The scientific reason for each step
is in docs/VASCULAR_GRAPH.md.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from src.core.medical_volume import MedicalVolume
from src.core.geometry import Frame
from src.vascular_module.graph import (BIFURCATION, ENDPOINT, KINDS, ROOT, Edge, Node,
                                       VascularGraph)
from src.vascular_module.roots import (MIN_ROOT_DIAMETER_MM, drop_upstream, find_portal_root,
                                       ivc_contacts)
from src.vascular_module.skeleton import (FULL, break_loops, extend_tips, skeletonise,
                                          voxel_links)
from src.vascular_module.tree import SegmentTree

MAX_SNAP_MM = 5.0           # a manual root must be this close to the vessel


def build_vascular_graph(vessel: MedicalVolume, kind: str, *, liver: MedicalVolume = None,
                         ivc: MedicalVolume = None, root_labels: MedicalVolume = None,
                         manual_roots=None, iso_mm: float = None,
                         min_branch_mm: float = None) -> VascularGraph:
    """Build the graph of ONE vascular system from its own mask.

    kind         : "portal" (one root) or "hepatic" (one or more roots)
    liver        : needed to find the portal root automatically
    ivc          : needed to find hepatic roots, unless root_labels is given
    root_labels  : hepatic roots already located (1, 2, ...), see venous_split
    manual_roots : LPS points replacing the automatic roots
    iso_mm       : isotropic spacing (default: the finest CT spacing)
    min_branch_mm: an end branch sticking out less than this is a spur
                   (default: two of the coarsest voxels)
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    for name, other in (("liver", liver), ("ivc", ivc), ("root_labels", root_labels)):
        if other is not None and not vessel.geometry_matches(other):
            raise ValueError(f"The {name} mask is not on the grid of the vessel mask.")
    mask = np.asarray(vessel.voxel_data) > 0
    if not mask.any():
        raise ValueError(f"The {kind} vessel mask is empty.")
    spacing = np.asarray(vessel.spacing_zyx, float)
    iso = float(spacing.min()) if iso_mm is None else float(iso_mm)
    if not 0 < iso <= spacing.min() + 1e-6:
        raise ValueError(f"iso_mm must not exceed the finest voxel size ({spacing.min():.3f} mm): "
                         "thin vessels would be lost.")
    coarsest = float(spacing.max())
    if min_branch_mm is None:
        min_branch_mm = 2.0 * coarsest

    frame = Frame(vessel)
    labels, count = ndimage.label(mask, FULL)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    graph = VascularGraph(kind, settings=dict(
        iso_mm=iso, min_branch_mm=float(min_branch_mm), source_spacing_xyz_mm=
        [float(s) for s in vessel.spacing]))

    wanted = _root_points(graph, kind, labels, sizes, frame, liver, ivc, root_labels,
                          manual_roots)
    boxes = ndimage.find_objects(labels)
    for label, points in wanted.items():
        box = boxes[label - 1]
        corner = [s.start for s in box]
        piece = skeletonise(labels[box] == label, corner, spacing, iso)
        links = extend_tips(piece, voxel_links(piece))
        roots = _snap(graph, piece, points)
        # The automatic portal root is a property of the finished tree.
        links, loops, separations = break_loops(piece, links, roots)
        graph.loops_broken += [frame.describe(cut) for cut in loops]
        graph.root_separations += [frame.describe(cut) for cut in separations]
        if kind == "portal":
            roots, links = _portal_root(graph, piece, links, roots, liver, spacing,
                                        min_branch_mm, frame)
        tree = SegmentTree(piece, links, roots)
        tree.prune(min_branch_mm)
        tree.merge_junctions(coarsest)
        _append(graph, tree, frame)

    _report_disconnected(graph, labels, sizes, set(wanted), frame)
    graph.check()
    return graph


# ---------------------------------------------------------------- roots
def _root_points(graph, kind, labels, sizes, frame, liver, ivc, root_labels, manual):
    """{component label: root points in zyx mm}; no points = find it on the tree."""
    if manual is not None:
        points = np.asarray(manual, float).reshape(-1, 3)
        if not len(points) or not np.isfinite(points).all():
            raise ValueError("A manual root must be a finite (x, y, z) point in LPS mm.")
        if kind == "portal" and len(points) != 1:
            raise ValueError("The portal tree has exactly one root.")
        graph.root_method = "manual"
        voxels = np.argwhere(labels)
        finder = cKDTree(voxels * frame.spacing)
        found = {}
        for lps in points:
            distance, index = finder.query(frame.mm(lps))
            if distance > MAX_SNAP_MM:
                raise ValueError(f"The manual root {lps.tolist()} is {distance:.1f} mm away from "
                                 f"the {kind} vessels (at most {MAX_SNAP_MM:g} mm allowed).")
            found.setdefault(int(labels[tuple(voxels[index])]), []).append(frame.mm(lps))
        return found

    if kind == "portal":
        if liver is None:
            raise ValueError("Finding the portal root needs the liver mask (or a manual root): "
                             "the splenic and mesenteric veins cannot be told from the trunk "
                             "without it.")
        graph.root_method = "trunk at the hilum (liver mask)"
        return {int(sizes[1:].argmax()) + 1: []}

    if root_labels is not None:
        graph.root_method = "given root labels"
        contacts = np.where(labels > 0, np.asarray(root_labels.voxel_data), 0)
    elif ivc is not None:
        graph.root_method = "contact with the IVC mask"
        contacts, small = ivc_contacts(labels > 0, np.asarray(ivc.voxel_data) > 0, frame.spacing)
        if small:
            graph.warnings.append(f"{small} contact(s) with the IVC smaller than "
                                  f"{MIN_ROOT_DIAMETER_MM:g} mm were not taken as roots.")
    else:
        raise ValueError("Finding the hepatic roots needs the IVC mask, root labels or manual "
                         "roots.")
    found = {}
    for number in np.unique(contacts[contacts > 0]):
        voxels = np.argwhere(contacts == number)
        component = int(labels[tuple(voxels[0])])
        found.setdefault(component, []).append(voxels.mean(axis=0) * frame.spacing)
    if not found:
        raise ValueError("No hepatic vein reaches the IVC. Give a manual root.")
    return found


def _snap(graph, piece, points) -> list:
    """Nearest skeleton voxels; two roots inside one lumen are one opening."""
    roots = []
    for point in points:
        voxel = piece.nearest(point)
        gaps = np.linalg.norm(piece.mm[roots] - piece.mm[voxel], axis=1) if roots else []
        if any(gap <= max(piece.radius[voxel], piece.radius[r]) for gap, r in zip(gaps, roots)):
            graph.warnings.append("Two roots within one vessel radius were merged.")
            continue
        roots.append(voxel)
    return roots


def _portal_root(graph, piece, links, roots, liver, spacing, min_branch_mm, frame):
    """(roots, links) with the root on the trunk and everything upstream removed."""
    if liver is None:
        graph.warnings.append("No liver mask: vessels upstream of the portal root, if any, "
                              "are listed as its branches.")
        return roots, links
    index = np.rint(piece.mm / spacing).astype(int)
    index = np.clip(index, 0, np.array(liver.voxel_data.shape) - 1)
    in_liver = np.asarray(liver.voxel_data)[tuple(index.T)] > 0
    if not roots:
        # Spurs would look like junctions on the trunk: prune first, from an end
        # of the longest path, which can never be a spur itself.
        if len(links):
            links = _prune_unrooted(piece, links, min_branch_mm)
        roots = [find_portal_root(piece, links, _on_tree(in_liver, links))]
    links, removed = drop_upstream(piece, links, roots[0], in_liver) if len(links) else (links, [])
    graph.excluded_upstream = removed
    lost = sum(side["in_liver_mm"] for side in removed)
    if lost > 10.0:
        graph.warnings.append(f"{lost:.0f} mm of the excluded upstream vessels lie inside the "
                              "liver: check the portal root.")
    return roots, links


def _on_tree(in_liver, links):
    on = np.zeros_like(in_liver)
    on[np.unique(links)] = True
    return in_liver & on if len(links) else in_liver


def _prune_unrooted(piece, links, min_branch_mm):
    around = SegmentTree(piece, links, [int(links[0, 0])])
    reach = {around.roots[0]: 0.0}
    stack = list(around.roots)
    while stack:
        node = stack.pop()
        for child in around.children[node]:
            reach[child] = reach[node] + around.length(child)
            stack.append(child)
    tree = SegmentTree(piece, links, [max(reach, key=reach.get)])
    tree.prune(min_branch_mm)
    return tree.links()


# ---------------------------------------------------------------- measures
def _smooth(points, sigma=2.0):
    """Gaussian smoothing along the path; both ends stay exactly in place."""
    if len(points) < 3:
        return points
    pad = int(np.ceil(3 * sigma))
    padded = np.pad(points, ((pad, pad), (0, 0)), mode="reflect", reflect_type="odd")
    smooth = ndimage.gaussian_filter1d(padded, sigma, axis=0, truncate=3.0)[pad:-pad]
    smooth[0], smooth[-1] = points[0], points[-1]
    return smooth


def _append(graph, tree, frame):
    """Turn the segments into nodes and edges, parents before children."""
    piece, prefix = tree.piece, graph.kind[0].upper()
    names, edge_to = {}, {}

    def add_node(voxel, kind):
        names[voxel] = f"{prefix}_n{len(graph.nodes)}"
        graph.nodes.append(Node(names[voxel], kind, frame.point(piece.mm[voxel]),
                                round(2.0 * float(piece.radius[voxel]), 2)))

    for root in tree.roots:
        add_node(root, ROOT)
    queue = [(root, child) for root in tree.roots for child in tree.children[root]]
    for start, end in queue:
        add_node(end, BIFURCATION if tree.children[end] else ENDPOINT)
        points = _smooth(piece.mm[tree.parent[end][1]])
        # Inside a junction the section is that of the widest vessel there, and
        # at a tip it shrinks because the mask ends: measure between the two.
        free = np.ones(len(points), bool)
        for node in (start, end):
            free &= np.linalg.norm(points - piece.mm[node], axis=1) > piece.radius[node]
        reliable = bool(free.any())
        use = np.nonzero(free)[0] if reliable else np.arange(len(points))
        tangents = np.gradient(points, axis=0)
        path = tree.parent[end][1]
        measured = np.array([piece.section_diameter(
            points[i], tangents[i] / np.linalg.norm(tangents[i]), piece.radius[path[i]])
            for i in use])
        edge = Edge(id=f"{prefix}_e{len(graph.edges)}", start_node=names[start],
                    end_node=names[end], parent=edge_to[start].id if start in edge_to else None,
                    children=[], centerline_lps=[frame.point(p) for p in points],
                    length_mm=round(float(np.linalg.norm(np.diff(points, axis=0),
                                                         axis=1).sum()), 3),
                    mean_diameter_mm=round(float(measured.mean()), 3),
                    min_diameter_mm=round(float(measured.min()), 3),
                    diameter_reliable=reliable)
        if edge.parent:
            edge_to[start].children.append(edge.id)
        edge_to[end] = edge
        graph.edges.append(edge)
        queue.extend((end, child) for child in tree.children[end])


def _report_disconnected(graph, labels, sizes, rooted, frame):
    """List every piece that reaches no root, with its gap to the rooted vessels."""
    others = [label for label in range(1, len(sizes)) if label not in rooted]
    if not others:
        return
    main = np.argwhere(np.isin(labels, list(rooted))) * frame.spacing
    finder = cKDTree(main)
    voxel_ml = float(np.prod(frame.spacing)) * abs(np.linalg.det(frame.axes)) / 1000.0
    boxes = ndimage.find_objects(labels)
    for label in sorted(others, key=lambda i: -sizes[i]):
        box = boxes[label - 1]
        voxels = (np.argwhere(labels[box] == label) + [s.start for s in box]) * frame.spacing
        gaps, index = finder.query(voxels)
        near = int(gaps.argmin())
        graph.disconnected.append(dict(
            voxels=int(sizes[label]), volume_ml=round(float(sizes[label]) * voxel_ml, 4),
            nearest_point_lps=frame.point(voxels[near]),
            rooted_point_lps=frame.point(main[index[near]]),
            gap_mm=round(float(gaps[near]), 2)))
    total = sum(d["volume_ml"] for d in graph.disconnected)
    graph.warnings.append(f"{len(others)} disconnected piece(s), {total:.2f} ml, are not in the "
                          "graph.")
