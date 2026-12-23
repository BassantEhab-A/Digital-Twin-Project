"""Vascular assessment of a cut: which vessels are crossed, what the remnant loses.

One function, assess_cut(), for every cut method. It needs to know one thing
about a cut, which points it removes:
    a CutPlane      -> side of the plane (fast check, before validation)
    a removed mask  -> voxel lookup      (validated plane, freehand or brush)
Everything that does not depend on the cut is computed once, in CutContext.

Tissue is linked to vessels by nearest branch: a GEOMETRIC APPROXIMATION, not
measured perfusion. The principle of every step is in docs/CUT_ASSESSMENT.md.
Research use only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from src.resection_module.plane_cut import CutPlane
from src.resection_module.safety import DEFAULT_THRESHOLDS, DISCLAIMER, CutThresholds
from src.vascular_module import SEGMENTS, nearest_branch
from src.core.geometry import Frame
from src.vascular_module.territories import LABEL as TERRITORY_LABEL

EXPECTED, WARNING, UNKNOWN, CRITICAL = "EXPECTED", "WARNING", "UNKNOWN", "CRITICAL"
# A known danger outranks missing data; missing data outranks a mild finding.
LEVEL_RANK = {EXPECTED: 0, WARNING: 1, UNKNOWN: 2, CRITICAL: 3}
TREES = ("portal", "hepatic")
_FLOW = {"portal": "inflow", "hepatic": "outflow"}


def worst(levels) -> str:
    return max(levels, key=LEVEL_RANK.get, default=EXPECTED)


# ---------------------------------------------------------------- context
class CutContext:
    """Everything about the liver and its vessels that no cut changes.

    graphs   : {"portal": VascularGraph or None, "hepatic": ...}
    missing  : {"portal": why there is no graph}, for the report
    segments : SegmentMap or None
    tumor    : tumour voxels are left out of every volume, as in the FLR
    """

    def __init__(self, liver, graphs: dict, segments=None, tumor=None, missing=None):
        self.liver_volume = liver
        self.frame = Frame(liver)
        self.liver = np.asarray(liver.voxel_data) > 0
        self.segments = segments
        self.notes = []
        if segments is not None and not liver.geometry_matches(segments.volume):
            raise ValueError("The Couinaud masks are not on the grid of the liver mask.")
        self.missing, self.trees = {}, {}
        for kind in TREES:
            graph = graphs.get(kind)
            if graph is None:
                self.missing[kind] = (missing or {}).get(kind) or f"No {kind} graph."
                continue
            if graph.kind != kind:
                raise ValueError(f"Expected a {kind} graph, got a {graph.kind} graph.")
            try:
                self.trees[kind] = _Tree(graph, liver, self)
            except ValueError as error:              # e.g. no vessel inside this liver
                self.missing[kind] = str(error)

        # every tree lists the liver voxels in the same order
        self.voxels = (next(iter(self.trees.values())).near.voxels if self.trees
                       else np.argwhere(self.liver).astype(np.int32))
        self.voxel_lps = self.frame.lps(self.voxels * self.frame.spacing).astype(np.float32)
        self.voxel_ml = (float(np.prod(self.frame.spacing))
                         * abs(np.linalg.det(self.frame.axes)) / 1000.0)
        self.functional = np.ones(len(self.voxels), bool)
        if tumor is not None:
            if not liver.geometry_matches(tumor):
                raise ValueError("The tumour mask is not on the grid of the liver mask.")
            self.functional = ~(np.asarray(tumor.voxel_data)[tuple(self.voxels.T)] > 0)
        self.voxel_segment = (None if segments is None
                              else segments.labels[tuple(self.voxels.T)])

    def removal_test(self, cut):
        """Function: LPS points -> removed or not. Only liver tissue is removed."""
        if isinstance(cut, CutPlane):
            return lambda p: (cut.signed_distance(p) > 0) & self.frame.sample(self.liver, p)
        if not self.liver_volume.geometry_matches(cut):
            raise ValueError("The removed mask is not on the grid of the liver mask.")
        removed = np.asarray(cut.voxel_data) > 0
        if (removed & ~self.liver).any():
            raise ValueError("The removed mask reaches outside the liver mask.")
        return lambda p: self.frame.sample(removed, p)

    def removed_voxels(self, cut):
        """The same for every liver voxel at once, without looking up positions."""
        if isinstance(cut, CutPlane):
            normal = np.asarray(cut.normal, np.float32)
            return self.voxel_lps @ normal > np.float32(np.dot(cut.origin, cut.normal))
        return np.asarray(cut.voxel_data)[tuple(self.voxels.T)] > 0

    def liver_proxy(self, points):
        """Points in a vessel lumen left out of the liver mask, moved into the liver.

        Such a lumen is a hole in the axial slices. Without this, a vessel in the
        removed part would look as if it were not removed.
        """
        filled = np.stack([ndimage.binary_fill_holes(s) for s in self.liver])
        hole = self.frame.sample(filled & ~self.liver, points)
        if not hole.any():
            return points
        shell = np.argwhere(self.liver & ndimage.binary_dilation(filled & ~self.liver))
        shell = self.frame.lps(shell * self.frame.spacing)
        points = points.copy()
        points[hole] = shell[cKDTree(shell).query(points[hole])[1]]
        return points


class _Tree:
    """One vascular graph prepared for repeated cuts."""

    def __init__(self, graph, liver, context):
        self.graph = graph
        self.near = nearest_branch(graph, liver)
        self.points = self.near.points
        self.probe = context.liver_proxy(self.points)         # where removal is tested
        self.edge = self.near.edge
        count = len(graph.edges)
        self.bounds = np.searchsorted(self.edge, np.arange(count + 1))
        position = {e.id: i for i, e in enumerate(graph.edges)}
        self.parent = [None if e.parent is None else position[e.parent] for e in graph.edges]
        # share of the liver that depends on each edge
        share = np.bincount(self.edge[self.near.nearest], minlength=count).astype(float)
        for i in reversed(range(count)):
            if self.parent[i] is not None:
                share[self.parent[i]] += share[i]
        self.share_percent = 100.0 * share / len(self.near.nearest)
        self.diameter = np.array([e.mean_diameter_mm for e in graph.edges])


# ---------------------------------------------------------------- result
@dataclass(frozen=True)
class AffectedBranch:
    """Part of a vessel in the remnant that the cut affects."""
    tree: str
    edge: str
    state: str                      # "cut off" from its root, or "close" to the cut
    level: str                      # of the cut that causes it
    diameter_mm: float
    lines: list                     # [(n, 3) LPS mm], n >= 2


def unknown_report(reason: str) -> dict:
    """Report entry of a cut that could not be assessed: never left out."""
    return dict(disclaimer=DISCLAIMER, level=UNKNOWN, data_complete=False, reasons=[reason])


@dataclass
class CutAssessment:
    level: str
    stage: str                      # "preview (plane, on the graph)" or "validated masks"
    reasons: list
    trees: dict                     # {"portal": {...}, "hepatic": {...}}
    crossed: list                   # one row per crossed edge
    volumes: dict
    thresholds: dict
    notes: list = field(default_factory=list)
    # AffectedBranch list, to draw the branches in 3D. Not written in the report.
    affected: list = field(default_factory=list, repr=False, compare=False)

    @property
    def data_complete(self) -> bool:
        return all(t["data_complete"] for t in self.trees.values())

    def to_dict(self) -> dict:
        return dict(disclaimer=DISCLAIMER, level=self.level, stage=self.stage, data_complete=self.data_complete,
                    reasons=self.reasons, trees=self.trees, crossed_edges=self.crossed,
                    volumes=self.volumes, thresholds=self.thresholds, notes=self.notes,
                    territory_method=TERRITORY_LABEL)


# ---------------------------------------------------------------- assessment
def assess_cut(context: CutContext, cut, thresholds: CutThresholds = None) -> CutAssessment:
    """Assess a plane (CutPlane) or any validated cut (removed MedicalVolume)."""
    limits = thresholds or DEFAULT_THRESHOLDS
    removed_at = context.removal_test(cut)
    removed = context.removed_voxels(cut)
    remnant = context.functional & ~removed
    remnant_ml = float(remnant.sum()) * context.voxel_ml
    total_ml = float(context.functional.sum()) * context.voxel_ml

    along_cut = _sample_along_cut(context, removed_at, removed, limits)
    trees, crossed, keeps, far = {}, [], {}, np.zeros(len(removed), bool)
    affected = []
    for kind in TREES:
        if kind in context.missing:
            trees[kind] = dict(level=UNKNOWN, data_complete=False, remnant_affected_ml=None,
                               remnant_affected_percent=None,
                               reasons=[f"{kind}: {context.missing[kind]} The {_FLOW[kind]} of the "
                                        "remnant is UNKNOWN."])
            continue
        trees[kind], rows, keeps[kind], tree_far, branches = _assess_tree(
            context, context.trees[kind], cut, removed_at, remnant, along_cut, limits)
        crossed += rows
        affected += branches
        far |= tree_far

    volumes = dict(functional_liver_ml=total_ml, remnant_ml=remnant_ml,
                   remnant_percent=_percent(remnant_ml, total_ml))
    for kind in TREES:
        volumes[f"remnant_keeping_{_FLOW[kind]}_ml"] = (
            float((remnant & keeps[kind]).sum()) * context.voxel_ml if kind in keeps else None)
    both = remnant & keeps["portal"] & keeps["hepatic"] if len(keeps) == 2 else None
    both_ml = None if both is None else float(both.sum()) * context.voxel_ml
    volumes.update(
        remnant_keeping_both_ml=both_ml,
        remnant_keeping_both_percent=None if both is None else _percent(both_ml, total_ml),
        # of those: tissue too far from a vessel for the answer to be trusted
        keeping_both_but_far_from_a_vessel_ml=(
            None if both is None else float((both & far).sum()) * context.voxel_ml))

    notes = list(context.notes)
    if not removed.any():
        notes.append("The cut removes no liver tissue.")
    if context.segments is None:
        notes.append("No Couinaud masks: affected segments are UNKNOWN.")
    level = worst(t["level"] for t in trees.values())
    if not remnant.any():
        level = CRITICAL
        notes.append("Nothing of the functional liver is left.")
    return CutAssessment(
        level=level,
        stage="preview (plane, on the graph)" if isinstance(cut, CutPlane) else "validated masks",
        reasons=[r for t in trees.values() for r in t["reasons"]], trees=trees, crossed=crossed,
        volumes={k: v if v is None else round(v, 2) for k, v in volumes.items()},
        thresholds=limits.to_dict(), notes=notes, affected=affected)


def _percent(part, whole) -> float:
    return 100.0 * part / whole if whole else 0.0


def _assess_tree(context, tree, cut, removed_at, remnant, along_cut, limits):
    """(summary, crossed rows, liver voxels keeping their path, voxels far from vessels,
    affected branches)."""
    kind = tree.graph.kind
    gone = removed_at(tree.probe)
    cause, rows = _follow_from_root(tree, gone)

    voxel_cause = cause[tree.near.nearest]
    keeps = voxel_cause < 0
    lost = remnant & ~keeps
    remnant_ml = float(remnant.sum()) * context.voxel_ml
    affected_ml = np.bincount(voxel_cause[lost], minlength=len(rows)) * context.voxel_ml

    for number, row in enumerate(rows):
        i = row.pop("_index")
        edge = tree.graph.edges[i]
        trunk = bool(tree.share_percent[i] >= limits.trunk_share_percent)
        major = bool(tree.diameter[i] >= limits.major_diameter_mm)
        ml = float(affected_ml[number])
        row.update(
            role="trunk" if trunk else "major branch" if major else "branch",
            mean_diameter_mm=round(edge.mean_diameter_mm, 1),
            min_diameter_mm=round(edge.min_diameter_mm, 1),
            diameter_reliable=edge.diameter_reliable,
            liver_depending_percent=round(float(tree.share_percent[i]), 1),
            segment_at_cut=None, remnant_affected_ml=round(ml, 2),
            remnant_affected_percent=round(_percent(ml, remnant_ml), 2),
            remnant_affected_by_segment_ml=None)
        if context.segments is not None:
            label = context.segments.frame.sample(context.segments.labels,
                                                  np.array([row["position_lps"]]))[0]
            row["segment_at_cut"] = SEGMENTS.get(int(label), "none")
            by = np.bincount(context.voxel_segment[lost & (voxel_cause == number)],
                             minlength=9) * context.voxel_ml
            row["remnant_affected_by_segment_ml"] = {
                SEGMENTS.get(int(s), "none"): round(float(by[s]), 2)
                for s in np.argsort(-by, kind="stable") if by[s] >= 0.005}
        row["level"], row["reasons"] = _row_level(row, limits)

    total = float(affected_ml.sum())
    percent = _percent(total, remnant_ml)
    reasons, level = [], worst([r["level"] for r in rows])
    for row in rows:
        reasons += [f"{kind} {row['edge']}: {text}" for text in row["reasons"]]
    loses = f"{kind}: {total:.1f} mL ({percent:.1f} %) of the remnant loses its {_FLOW[kind]}"
    if percent >= limits.critical_affected_percent:
        level = CRITICAL
        reasons.append(loses + ".")
    elif percent >= limits.warning_affected_percent:
        level = worst([level, WARNING])
        reasons.append(loses + ".")

    close = _close_major_vessels(context, tree, cut, removed_at, cause, limits)
    if close:
        level = worst([level, WARNING])
        nearest = min(close, key=lambda c: (c["distance_mm"], -c["diameter_mm"]))
        reasons.append(f"{kind}: the cut passes within {limits.close_to_major_mm:g} mm of "
                       f"{len(close)} major vessel(s) that stay; closest {nearest['edge']} "
                       f"({nearest['diameter_mm']:.1f} mm wide) at {nearest['distance_mm']:.1f} mm.")
    far = tree.near.distance > limits.max_vessel_distance_mm
    far_ml = float((remnant & far).sum()) * context.voxel_ml
    gaps = _incomplete_near_cut(context, tree, removed_at, limits)
    far_share = 100.0 * float(far[along_cut].mean()) if len(along_cut) else 0.0
    if far_share > limits.unknown_far_percent:
        gaps.append(f"{far_share:.0f} % of the remnant along the cut is more than "
                    f"{limits.max_vessel_distance_mm:g} mm from any vessel of the graph")
    if gaps:
        level = worst([level, UNKNOWN])
        reasons += [f"{kind}: {gap}: the graph may be incomplete here." for gap in gaps]

    affected = _affected_branches(tree, gone, cause, rows, close)
    summary = dict(level=level, data_complete=not gaps, remnant_affected_ml=round(total, 2),
                   remnant_affected_percent=round(percent, 2),
                   crossed_edges=len(rows), roots=len(tree.graph.roots),
                   roots_removed=sum(r["root_removed"] for r in rows),
                   close_major_vessels=close,
                   branches_cut_off_in_remnant=[b.edge for b in affected if b.state == "cut off"],
                   remnant_far_from_vessels_ml=round(far_ml, 2),
                   reasons=reasons)
    return summary, rows, keeps, far, affected


def _affected_branches(tree, gone, cause, rows, close) -> list:
    """What to highlight: vessels left in the remnant without a path to their root,
    and major vessels that pass close to the cut."""
    found = []

    def add(i, wanted, state, level):
        points = tree.points[tree.bounds[i]:tree.bounds[i + 1]]
        lines = _runs(points, wanted)
        if lines:
            edge = tree.graph.edges[i]
            found.append(AffectedBranch(tree.graph.kind, edge.id, state, level,
                                        float(tree.diameter[i]), lines))

    for i in range(len(tree.graph.edges)):
        part = slice(tree.bounds[i], tree.bounds[i + 1])
        left = (cause[part] >= 0) & ~gone[part]
        if left.any():                               # an edge has one cause at most
            add(i, left, "cut off", rows[cause[part].max()]["level"])
    position = {e.id: i for i, e in enumerate(tree.graph.edges)}
    for vessel in close:
        i = position[vessel["edge"]]
        add(i, np.ones(tree.bounds[i + 1] - tree.bounds[i], bool), "close", WARNING)
    return found


def _runs(points, wanted, factor=3.0) -> list:
    """Split the wanted points into unbroken lines (also where the vessel leaves the liver)."""
    index = np.flatnonzero(wanted)
    if len(index) < 2:
        return []
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    jump = steps > factor * np.median(steps)
    breaks = [k + 1 for k in range(len(index) - 1)
              if index[k + 1] != index[k] + 1 or jump[index[k]]]
    return [points[run] for run in np.split(index, breaks) if len(run) > 1]


def _follow_from_root(tree, gone):
    """Walk every edge from its root and note where the path is first cut.

    cause[point] = number of the row that cut the point off, -1 = still on a
    path to its root. A path once cut stays cut, even if the vessel comes back
    into the remnant. Remnant volumes are counted at the FIRST cut only, so
    they can be added up.
    """
    cause = np.full(len(gone), -1, np.int32)
    rows = []
    for i, edge in enumerate(tree.graph.edges):
        part = slice(tree.bounds[i], tree.bounds[i + 1])
        out = gone[part]
        parent = tree.parent[i]
        before = -1 if parent is None else int(cause[tree.bounds[parent + 1] - 1])
        root_removed = parent is None and bool(out[0])
        crossings = np.flatnonzero(out[1:] != out[:-1]) + 1
        if len(crossings) or root_removed:
            first = 0 if root_removed else int(crossings[0])
            rows.append(dict(
                tree=tree.graph.kind, edge=edge.id, crossings=len(crossings),
                position_lps=[round(float(v), 1) for v in tree.points[part][first]],
                root_removed=root_removed, already_cut_off=before >= 0, _index=i))
            if before < 0:
                cause[part.start + first:part.stop] = len(rows) - 1
        if before >= 0:
            cause[part] = before
    return cause, rows


def _row_level(row, limits):
    if row["already_cut_off"]:
        return EXPECTED, []                    # judged at the first cut upstream
    found = []
    vessel = f"{row['mean_diameter_mm']:.1f} mm {row['role']}"
    if row["root_removed"]:
        found.append((CRITICAL, f"the root of this vessel is removed ({vessel})"))
    elif row["role"] == "trunk":
        found.append((CRITICAL, f"trunk cut ({vessel}, {row['liver_depending_percent']:.0f} % of "
                                "the liver depends on it)"))
    elif row["role"] == "major branch" and limits.major_cut_always_critical:
        found.append((CRITICAL, f"major branch cut ({vessel})"))
    percent = row["remnant_affected_percent"]
    if percent >= limits.warning_affected_percent:
        level = CRITICAL if percent >= limits.critical_affected_percent else WARNING
        found.append((level, f"{row['remnant_affected_ml']:.1f} mL of remnant depends on it"))
    return worst(level for level, _ in found), [text for _, text in found]


# ---------------------------------------------------------------- near the cut
def _directions(count=200):
    """Unit vectors spread evenly over the sphere (Fibonacci lattice)."""
    k = np.arange(count) + 0.5
    z = 1.0 - 2.0 * k / count
    angle = np.pi * (1.0 + np.sqrt(5.0)) * k
    r = np.sqrt(1.0 - z ** 2)
    return np.stack([r * np.cos(angle), r * np.sin(angle), z], axis=1)


_SPHERE = _directions()


def _removed_distance(removed_at, point, reach, step):
    """Distance from a point to the nearest removed tissue, or inf beyond `reach`."""
    radii = np.arange(1, int(np.ceil(reach / step)) + 1) * step
    probes = point + radii[:, None, None] * _SPHERE
    hit = removed_at(probes.reshape(-1, 3)).reshape(len(radii), -1).any(axis=1)
    return float(radii[hit.argmax()]) if hit.any() else np.inf


def _sample_along_cut(context, removed_at, removed, limits, count=4000):
    """Evenly spread remnant voxels with removed tissue within incomplete_near_mm."""
    if not removed.any():
        return np.empty(0, int)
    voxels = np.flatnonzero(~removed)
    voxels = voxels[::max(len(voxels) // count, 1)]
    probes = np.concatenate([_SPHERE[::4] * r for r in
                             np.linspace(0.25, 1.0, 4) * limits.incomplete_near_mm])
    points = context.voxel_lps[voxels].astype(float)
    hit = removed_at((points[:, None] + probes).reshape(-1, 3)).reshape(len(points), -1)
    return voxels[hit.any(axis=1)]


def _close_major_vessels(context, tree, cut, removed_at, cause, limits):
    """Major vessels that keep their path but pass close to the cut surface."""
    step = float(context.frame.spacing.min())
    found = []
    for i in np.flatnonzero(tree.diameter >= limits.major_diameter_mm):
        part = slice(tree.bounds[i], tree.bounds[i + 1])
        points = tree.points[part][cause[part] < 0]
        if not len(points) or (cause[part] >= 0).any():
            continue                                     # crossed: already reported
        points = points[::max(int(2.0 / step), 1)]       # points are half a voxel apart
        radius = 0.5 * tree.diameter[i]
        reach = radius + limits.close_to_major_mm
        if isinstance(cut, CutPlane):                    # nothing removed is nearer than this
            points = points[cut.signed_distance(points) > -reach]
        gap = min((_removed_distance(removed_at, p, reach, step) for p in points),
                  default=np.inf) - radius
        if gap < limits.close_to_major_mm:
            found.append(dict(edge=tree.graph.edges[i].id,
                              diameter_mm=round(float(tree.diameter[i]), 1),
                              distance_mm=round(max(float(gap), 0.0), 1)))
    return found


def _incomplete_near_cut(context, tree, removed_at, limits) -> list:
    """Gaps and opened loops of the graph that lie close to the cut surface."""
    def near(point):
        point = np.asarray(point, float)
        radii = np.linspace(0.0, limits.incomplete_near_mm, 11)
        probes = (point + radii[:, None, None] * _SPHERE).reshape(-1, 3)
        in_liver = context.frame.sample(context.liver, probes)
        out = removed_at(probes)
        return bool(out.any() and (in_liver & ~out).any())

    found = []
    for piece in tree.graph.disconnected:
        if piece["volume_ml"] < limits.ignored_piece_ml:
            continue
        ends = np.array([piece["nearest_point_lps"], piece["rooted_point_lps"]])
        kept, source_removed = ~removed_at(ends)[0], removed_at(ends)[1]
        if near(ends[0]) or near(ends[1]) or (kept and source_removed):
            found.append(f"a disconnected vessel piece ({piece['volume_ml']:.2f} mL, "
                         f"{piece['gap_mm']:.1f} mm gap) lies near the cut")
    for name, cuts in (("loop was opened", tree.graph.loops_broken),
                       ("link between two roots was cut", tree.graph.root_separations)):
        for cut in cuts:
            inside = context.frame.sample(context.liver, np.array([cut["point_lps"]]))[0]
            if inside and near(cut["point_lps"]):
                found.append(f"a {name} in the graph near the cut")
    return found
