"""Data model of one vascular tree (portal OR hepatic) and its JSON file.

A graph holds one system only; portal and hepatic graphs are separate objects
and separate files. Points are patient coordinates in LPS mm.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA = "vascular_graph/1"
KINDS = ("portal", "hepatic")
COORDINATES = "LPS mm (+X left, +Y posterior, +Z superior)"

ROOT, BIFURCATION, ENDPOINT = "root", "bifurcation", "endpoint"


@dataclass
class Node:
    id: str
    kind: str                       # root / bifurcation / endpoint
    point_lps: list
    diameter_mm: float


@dataclass
class Edge:
    """Vessel segment. Points run away from the root, node to node."""
    id: str
    start_node: str
    end_node: str
    parent: str | None              # edge id; None = starts at a root
    children: list                  # edge ids
    centerline_lps: list            # [[x, y, z], ...]
    length_mm: float
    mean_diameter_mm: float
    min_diameter_mm: float
    # False: the segment is shorter than the junctions or tips at its ends, so
    # its diameter is not that of a free vessel
    diameter_reliable: bool = True


@dataclass
class VascularGraph:
    kind: str
    nodes: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    root_method: str = ""
    disconnected: list = field(default_factory=list)      # pieces that reach no root
    loops_broken: list = field(default_factory=list)
    root_separations: list = field(default_factory=list)  # links cut between two roots
    excluded_upstream: list = field(default_factory=list) # portal: before the root
    warnings: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")

    def nodes_of(self, kind: str) -> list:
        return [n for n in self.nodes if n.kind == kind]

    @property
    def roots(self) -> list:
        return self.nodes_of(ROOT)

    @property
    def total_length_mm(self) -> float:
        return float(sum(e.length_mm for e in self.edges))

    def check(self) -> None:
        """Raise ValueError unless this is a forest with consistent links."""
        nodes = {n.id: n for n in self.nodes}
        edges = {e.id: e for e in self.edges}
        if len(nodes) != len(self.nodes) or len(edges) != len(self.edges):
            raise ValueError("Duplicate node or edge id.")
        arriving, leaving = {}, {}
        for e in self.edges:
            if e.start_node not in nodes or e.end_node not in nodes:
                raise ValueError(f"Edge {e.id} refers to a missing node.")
            if e.end_node in arriving:
                raise ValueError(f"Node {e.end_node} has two parents.")
            arriving[e.end_node] = e.id
            leaving.setdefault(e.start_node, []).append(e.id)
        listed = set()
        for e in self.edges:
            if e.parent != arriving.get(e.start_node):
                raise ValueError(f"Edge {e.id} has a wrong parent.")
            if e.parent is not None and e.parent not in listed:
                raise ValueError(f"Edge {e.id} is listed before its parent.")
            listed.add(e.id)
            if sorted(e.children) != sorted(leaving.get(e.end_node, [])):
                raise ValueError(f"Edge {e.id} has wrong children.")
        for n in self.nodes:
            if (n.kind == ROOT) != (n.id not in arriving):
                raise ValueError(f"Node {n.id}: only a root may have no parent.")
        # every node has one parent at most, so walking down from the roots
        # reaches all of them exactly when there is no cycle
        seen, stack = set(), [n.id for n in self.roots]
        while stack:
            node = stack.pop()
            seen.add(node)
            stack.extend(edges[e].end_node for e in leaving.get(node, []))
        if seen != set(nodes):
            raise ValueError("Some nodes cannot be reached from a root.")

    def fingerprint(self) -> str:
        """Identifies this exact graph, so that results refer to the right edge ids."""
        text = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return dict(schema=SCHEMA, coordinate_system=COORDINATES, **asdict(self))

    @classmethod
    def from_dict(cls, data: dict) -> "VascularGraph":
        data = dict(data)
        if data.pop("schema", None) != SCHEMA:
            raise ValueError(f"Not a {SCHEMA} file.")
        data.pop("coordinate_system", None)
        data["nodes"] = [Node(**n) for n in data["nodes"]]
        data["edges"] = [Edge(**e) for e in data["edges"]]
        graph = cls(**data)
        graph.check()
        return graph


def save_graph(graph: VascularGraph, path) -> Path:
    graph.check()
    path = Path(path)
    text = json.dumps(graph.to_dict(), indent=1, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def load_graph(path) -> VascularGraph:
    return VascularGraph.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
