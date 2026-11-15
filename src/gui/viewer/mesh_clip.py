"""Clipping the liver surface itself, so the two halves share one cut face.

Meshing `resected` and `remaining` as two masks - which is what the viewer did
before this module existed - gives two staircase surfaces that meet without
meeting, each carrying its own jagged face. Clipping the closed surface instead
gives both halves the same planar face, and turns each portion into a closed
polyhedron whose volume is a property of the geometry (the divergence theorem
over its own triangles, in patient millimetres) rather than a count of the
voxels it grew from.

`vtkClipClosedSurface`, through pyvista's `clip_closed_surface`, is the filter
that clips *and* caps, which is why it is used here instead of `clip`: an open
half is a hole, not a specimen. It needs a closed, manifold input and takes one
plane, so only a flat plane is clipped this way - an island still comes from
its masks, and `clip_liver_mesh` says so rather than pretending.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyvista as pv

from src.resection_module.cutting_plane import CuttingPlane

RESECTED = "resected"        # the specimen: the side the normal points to
REMAINING = "remaining"      # the future liver remnant
MARGIN = "margin"            # the band of liver inside the safety margin

MM3_PER_CM3 = 1000.0
MM2_PER_CM2 = 100.0
CLIP_TOLERANCE_MM = 1e-6     # how close a vertex may sit to the plane and stay
CUT_FACE_TOLERANCE_MM = 1e-4  # cap vertices are built on the plane (measured <1e-13)
CUT_FACE_NUDGE_MM = 0.05     # lifts the drawn face off the halves' own caps


@dataclass(frozen=True)
class MeshClip:
    """The portions of one clipped liver surface, and what they measure.

    An empty `portions` means the surface was not clipgable, and `problem`
    says why; the caller then draws the mask meshes it drew before.
    """

    portions: dict = field(default_factory=dict)     # region -> closed PolyData
    volumes_cm3: dict = field(default_factory=dict)  # region -> cm3 of that mesh
    total_cm3: float = 0.0                           # the liver that was divided
    cut_face_cm2: float = 0.0                        # the new faces, both sides
    cut_faces: tuple = ()                            # the drawn faces of the wound
    problem: str = ""

    @property
    def remnant_percent(self) -> float:
        if not self.total_cm3:
            return 0.0
        return 100.0 * self.volumes_cm3.get(REMAINING, 0.0) / self.total_cm3

    @property
    def balance_cm3(self) -> float:
        """What the portions fail to account for, so it can be stated not guessed."""
        return self.total_cm3 - sum(self.volumes_cm3.values())

    def summary(self) -> str:
        """One line: the numbers the clipped geometry itself carries."""
        if not self.portions:
            return self.problem or "nothing was clipped"
        line = (f"Mesh clip: specimen {self.volumes_cm3.get(RESECTED, 0.0):.1f} cm3, "
                f"remnant {self.volumes_cm3.get(REMAINING, 0.0):.1f} cm3 "
                f"({self.remnant_percent:.1f} % of {self.total_cm3:.1f} cm3), "
                f"cut face {self.cut_face_cm2:.1f} cm2")
        if MARGIN in self.volumes_cm3:
            line += f", margin band {self.volumes_cm3[MARGIN]:.1f} cm3"
        return line


def is_clippable(mesh) -> bool:
    """Whether `mesh` is a closed surface the clip filter may be handed.

    `clip_closed_surface` raises on an open edge, and the caps it builds are
    only sound when every edge is shared by two faces, so both are asked here
    instead of downstream.
    """
    return (mesh is not None and mesh.n_points > 0
            and mesh.n_open_edges == 0 and mesh.is_manifold)


def half_space(mesh, normal, origin, tolerance: float = CLIP_TOLERANCE_MM):
    """The closed part of `mesh` on the side `normal` points to, capped.

    The positive half-space is what survives, which is the same convention the
    `Cut` classes use for a specimen.
    """
    if mesh is None or mesh.n_points == 0:
        return pv.PolyData()
    return mesh.clip_closed_surface(normal=tuple(normal), origin=tuple(origin),
                                    tolerance=tolerance)


def _cap_on_plane(portion, origin, direction, offset_mm: float = CUT_FACE_NUDGE_MM):
    """The faces `portion`'s cap put on one plane, lifted `offset_mm` along it.

    The cap is the cells all of whose points the clipper built on the plane;
    everything else keeps at least one vertex off it. The lift is what lets the
    face be drawn as its own actor without fighting the half it was taken from,
    and `direction` says which half it lifts into: +1 for the specimen's face,
    -1 for the remnant's.
    """
    if portion is None or portion.n_cells == 0:
        return None
    signed = (np.asarray(portion.points, dtype=float)
              - np.asarray(origin, dtype=float)) @ np.asarray(direction, float)
    on_plane = np.abs(signed) <= CUT_FACE_TOLERANCE_MM

    faces = np.asarray(portion.faces)
    on_cell, i = [], 0
    while i < faces.size:
        count = int(faces[i])
        on_cell.append(bool(on_plane[faces[i + 1:i + 1 + count]].all()))
        i += count + 1
    chosen = np.flatnonzero(on_cell)
    if chosen.size == 0:
        return None

    face = portion.extract_cells(chosen).extract_surface(
        algorithm="dataset_surface")
    face.points = np.asarray(face.points, dtype=float) \
        + offset_mm * np.asarray(direction, float)
    return face


def clip_liver_mesh(mesh, cut, margin_mm: float = 0.0) -> MeshClip:
    """Split one closed liver surface by `cut`; the positive side is the specimen.

    With a margin the liver comes away in three closed portions - specimen,
    band, remnant - because the band is the slab between the two offset planes,
    and clipping a clip is still a clip: each pass keeps the surface closed.
    """
    if not is_clippable(mesh):
        return MeshClip(problem="the liver surface is not a closed mesh, "
                                 "so the halves are meshed from their masks")
    if not isinstance(cut, CuttingPlane):
        return MeshClip(problem=f"{cut.label} is not flat, so the halves are "
                                "meshed from their masks")

    origin = np.asarray(cut.point, dtype=float)
    normal = cut.normal_array                     # unit: CuttingPlane normalises it
    band = max(float(margin_mm), 0.0)
    near = origin - band * normal                 # the remnant-side face of the band
    far = origin + band * normal                  # the specimen-side face of it

    try:
        portions = {RESECTED: half_space(mesh, normal, far),
                    REMAINING: half_space(mesh, -normal, near)}
        if band > 0.0:
            portions[MARGIN] = half_space(half_space(mesh, normal, near),
                                          -normal, far)
    except Exception as error:                                    # noqa: BLE001
        # VTK filters fail on degenerate geometry they were never promised
        # would arrive; the mask meshes are still correct, just less honest.
        return MeshClip(problem=f"mesh clip failed: {type(error).__name__}: {error}")

    volumes = {region: float(portion.volume) / MM3_PER_CM3
               for region, portion in portions.items() if portion.n_cells}
    new_faces = (sum(float(portion.area) for portion in portions.values())
                 - float(mesh.area)) / 2.0

    # The wound itself: the specimen's face on the far plane and the remnant's
    # on the near one. With no band those are two complementary disks of one
    # section; with a band they are the two faces the at-risk rim lies between,
    # and the band's own caps stay with its halves.
    cut_faces = tuple(face for face in (
        _cap_on_plane(portions[RESECTED], far, normal),
        _cap_on_plane(portions[REMAINING], near, -normal),
    ) if face is not None)

    return MeshClip(portions=portions, volumes_cm3=volumes,
                    total_cm3=float(mesh.volume) / MM3_PER_CM3,
                    cut_face_cm2=max(new_faces, 0.0) / MM2_PER_CM2,
                    cut_faces=cut_faces)
