"""3D view (PyVista / VTK): structure surfaces, the cut liver and vessel flags.

The mouse tools (freehand contour, brush) are in surface_tools.py.
"""
from __future__ import annotations

import logging

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

from src.core.geometry import mask_world_bounds
from src.core.structures import STRUCTURE_BY_KEY
from src.gui.viewer.pane_header import PaneHeader
from src.gui.viewer.surface_tools import LINE_LIFT_MM, BrushTool, FreehandTool
from src.mesh_module import (SurfaceOptions, build_surface_from_volume,
                             prepare_mask_volume, validate_surface)
from src.resection_module import CAP_LABEL_ARRAY, LEVEL_COLORS

logger = logging.getLogger(__name__)

BACKGROUND = "#e8ebf0"
LIVER_CONTEXT_OPACITY = 0.30   # liver opacity while other structures are shown
BOX_COLOR = "magenta"
BOX_LINE_WIDTH = 1.5
BOX_PADDING = 15.0             # mm of padding around the liver bounds
LABEL_COLOR = "magenta"
LABEL_FONT_SIZE = 18
LABEL_OFFSET = 30.0            # mm from the box face to the label

IDLE_MESSAGE = "Run Segmentation to see the 3D structures."

# Virtual resection display
RESECTION_COLORS = {"retained": "#d98c7a", "removed": "#6b8fd6"}
RESECTION_CAP_COLORS = {"retained": "#8c3f2e", "removed": "#2f4f8f"}   # cut face
CUT_PLANE_COLOR = "#ffd60a"
CUT_PLANE_OPACITY = 0.25
CONTOUR_COLOR = "#e11d48"
CUT_SURFACE_COLOR = "#ffd60a"
FLAG_TUBE_SCALE = 1.2          # wider than the vessel, so that it covers its mesh
FLAG_MIN_RADIUS_MM = 1.0
FLAG_DEPTH_OFFSET = -66000     # large enough to pass in front of everything
FLAG_CUT_RADIUS_MM = 2.5       # ball where a vessel is cut


def flag_meshes(assessment) -> dict:
    """{level: PolyData} of affected branches (tubes) and cut positions (balls)."""
    parts = {}
    for branch in assessment.affected:
        radius = max(0.5 * branch.diameter_mm * FLAG_TUBE_SCALE, FLAG_MIN_RADIUS_MM)
        for line in branch.lines:
            # the centreline is sampled twice per voxel: far more than a tube needs
            line = np.vstack([line[:-1:4], line[-1:]])
            parts.setdefault(branch.level, []).append(
                pv.lines_from_points(line).tube(radius=radius, n_sides=10))
    for row in assessment.crossed:
        if not row["already_cut_off"]:
            parts.setdefault(row["level"], []).append(pv.Sphere(
                radius=FLAG_CUT_RADIUS_MM, center=row["position_lps"],
                theta_resolution=12, phi_resolution=12))
    return {level: pv.merge(meshes, merge_points=False) for level, meshes in parts.items()}


def build_mask_mesh(mask_volume, keep_largest=False):
    """vtkFlyingEdges3D surface of a mask MedicalVolume, in patient mm.

    Uses the mask's own spacing / origin / direction (see
    src.mesh_module.surface). Returns an empty PolyData if the mask is empty.
    Closedness and alignment are checked and logged to the console.
    """
    meshed = prepare_mask_volume(mask_volume, keep_largest)
    poly = build_surface_from_volume(meshed, SurfaceOptions())
    mesh = pv.wrap(poly)
    if mesh.n_points:
        report = validate_surface(poly, meshed)
        state = "closed" if report.is_closed else "NOT CLOSED"
        state += ", aligned" if report.is_aligned else ", NOT ALIGNED"
        logger.info("3D surface: %d triangles, %s, %.1f mL",
                    mesh.n_cells, state, report.signed_volume_ml)
    return mesh


class VolumeViewer3D(QWidget):
    """GPU-accelerated 3D view of the segmented structures and of a resection."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ct_volume = None
        self.masks = {}            # key -> MedicalVolume
        self.visible = set()
        self._meshes = {}          # key -> PolyData (cache)
        self._scene_ready = False
        self._dirty = False
        # virtual resection state (see "resection" section below)
        self._resection = None                       # {"retained": PolyData, "removed": PolyData}
        self._part_visible = {"retained": True, "removed": True}
        self._part_opacity = {"retained": 1.0, "removed": 0.35}
        self._cut_plane = None                       # (origin, normal, size)
        self._plane_bounds = None
        self._plane_visible = True
        self._widget_callback = None                 # set while the 3D plane widget is on
        self._plane_widget = None
        self._flags = {}                             # level -> PolyData, see flag_meshes
        self._flags_visible = True
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.header = PaneHeader("three_d", letters="")
        layout.addWidget(self.header)

        self.status = QLabel(IDLE_MESSAGE)
        self.status.setStyleSheet(
            "background:#f4f4f4; color:#333; padding:4px; font-size:11px;"
        )
        layout.addWidget(self.status)

        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor, 1)

        self.plotter.set_background(BACKGROUND)
        self.freehand = FreehandTool(self)
        self.brush = BrushTool(self)

    def set_volume(self, volume) -> None:
        """Kept for API compatibility — the CT itself is not rendered."""
        self.ct_volume = volume
        self._reset_masks()
        self.set_status(IDLE_MESSAGE)
        self._request_render()

    def set_masks(self, masks: dict, visible_keys) -> None:
        self.masks = dict(masks)
        self.visible = set(visible_keys) & set(self.masks)
        self._meshes.clear()
        self._request_render()

    def set_mask_visible(self, key: str, visible: bool) -> None:
        if key not in self.masks:
            return
        if visible:
            self.visible.add(key)
        else:
            self.visible.discard(key)
        if self._scene_ready and self.isVisible():
            self._safely(self._apply_visibility)      # incremental: no camera jump
        else:
            self._request_render()

    def clear_mask(self) -> None:
        self._reset_masks()
        self.set_status(IDLE_MESSAGE)
        self._request_render()

    clear_masks = clear_mask        # name used by QuadViewer.clear_masks

    def get_mesh(self, key: str):
        """Surface of a loaded structure (built on first use, then cached)."""
        if key not in self.masks:
            return None
        return self._get_mesh(key)

    # ------------------------------------------------------------ resection
    @property
    def resection_active(self) -> bool:
        return self._resection is not None

    def set_resection(self, retained, removed) -> None:
        """Show the two parts of a cut liver; the uncut liver is hidden."""
        self._resection = {"retained": pv.wrap(retained), "removed": pv.wrap(removed)}
        self._redraw_resection()

    def set_resection_part_visible(self, part: str, visible: bool) -> None:
        self._part_visible[part] = bool(visible)
        self._redraw_resection()

    def set_resection_opacity(self, part: str, opacity: float) -> None:
        self._part_opacity[part] = float(opacity)
        actor = self.plotter.actors.get(f"resection_{part}")
        if actor is not None:                       # cheap path: no re-upload
            actor.GetProperty().SetOpacity(self._part_opacity[part])
            self.plotter.render()
        else:
            self._redraw_resection()

    def set_cut_plane(self, origin, normal, size, bounds=None) -> None:
        self._cut_plane = (tuple(origin), tuple(normal), float(size))
        if bounds is not None:
            self._plane_bounds = tuple(bounds)
        if self._plane_widget is not None:          # keep the widget on the sliders' plane
            self._plane_widget.SetOrigin(*origin)
            self._plane_widget.SetNormal(*normal)
        self._redraw_resection()

    def set_plane_visible(self, visible: bool) -> None:
        self._plane_visible = bool(visible)
        self._redraw_resection()

    def enable_plane_widget(self, callback) -> None:
        """Interactive plane in the 3D view. callback(origin, normal) on release."""
        self._widget_callback = callback
        self._safely(self._ensure_plane_widget)
        self._redraw_resection()

    def disable_plane_widget(self) -> None:
        self._widget_callback = None
        self._remove_plane_widget()
        self._redraw_resection()

    # ------------------------------------------------------------ vessel flags
    def show_vessel_flags(self, assessment=None) -> None:
        """Highlight the branches affected by the cut (None = remove)."""
        if assessment is None and not self._flags:
            return
        self._flags = {} if assessment is None else flag_meshes(assessment)
        self._redraw_flags()

    def set_vessel_flags_visible(self, visible: bool) -> None:
        self._flags_visible = bool(visible)
        self._redraw_flags()

    def _redraw_flags(self) -> None:
        if self._scene_ready and self.isVisible():
            self._safely(self._draw_flags)
        else:
            self._request_render()

    def _draw_flags(self, render: bool = True) -> None:
        for level, color in LEVEL_COLORS.items():
            name = f"vessel_flags_{level}"
            self.remove_actor(name)
            if level not in self._flags or not self._flags_visible or self._resection is None:
                continue
            actor = self.plotter.add_mesh(
                self._flags[level], color=color, smooth_shading=True, ambient=0.45,
                name=name, reset_camera=False, render=False, pickable=False)
            # In front of the liver, which is opaque: only the depth test is
            # shifted, the position is unchanged.
            actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
            actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, FLAG_DEPTH_OFFSET)
        if render:
            self.plotter.render()

    # ------------------------------------------------------------ mouse tools (one at a time)
    def start_freehand(self, caster, on_finished) -> None:
        self.brush.stop()
        self.freehand.start(caster, on_finished)

    def start_brush(self, *args, **callbacks) -> None:
        """See BrushTool.start."""
        self.freehand.stop()
        self.brush.start(*args, **callbacks)

    # ------------------------------------------------------------ freehand cut
    def show_contour(self, points=None, direction=None, valid=True) -> None:
        """Closed contour on the surface (None = remove)."""
        self.remove_actor("freehand_contour")
        if points is not None and len(points) >= 2:
            lift = 0.0 if direction is None else LINE_LIFT_MM * np.asarray(direction)
            pts = np.asarray(points) - lift
            self.plotter.add_mesh(
                pv.lines_from_points(np.vstack([pts, pts[:1]])),
                color=CONTOUR_COLOR if valid else "#9ca3af", line_width=5,
                render_lines_as_tubes=True, name="freehand_contour", lighting=False,
                reset_camera=False, render=False, pickable=False)
        self.plotter.render()

    def show_cut_surface(self, poly=None, opacity=0.55) -> None:
        self.remove_actor("freehand_cut_surface")
        if poly is not None and poly.GetNumberOfPoints():
            self.plotter.add_mesh(
                pv.wrap(poly), color=CUT_SURFACE_COLOR, opacity=opacity,
                name="freehand_cut_surface", smooth_shading=False,
                reset_camera=False, render=False, pickable=False)
        self.plotter.render()

    def clear_cut_plane(self) -> None:
        self._cut_plane = None
        self.remove_actor("cut_plane")
        self.plotter.render()

    def clear_resection(self) -> None:
        self.brush.stop()
        self.freehand.stop()
        for name in ("freehand_contour", "freehand_cut_surface"):
            self.remove_actor(name)
        self._resection = None
        self._cut_plane = None
        self._widget_callback = None
        self._remove_plane_widget()
        self._flags = {}
        for name in ("resection_retained", "resection_removed", "cut_plane",
                     *(f"vessel_flags_{level}" for level in LEVEL_COLORS)):
            self.remove_actor(name)
        if self._scene_ready:
            self._safely(self._apply_visibility)    # brings the whole liver back
        else:
            self._request_render()

    def remove_actor(self, name: str) -> None:
        try:
            self.plotter.remove_actor(name, render=False)
        except Exception:
            pass

    def _remove_plane_widget(self) -> None:
        if self._plane_widget is not None:
            try:
                self.plotter.clear_plane_widgets()
            except Exception as err:
                logger.warning("Could not remove the plane widget: %s", err)
            self._plane_widget = None

    def _ensure_plane_widget(self) -> None:
        if self._widget_callback is None or self._plane_widget is not None:
            return
        if self._cut_plane is None or self._plane_bounds is None:
            return
        origin, normal, _ = self._cut_plane

        def on_move(new_normal, new_origin):
            if self._widget_callback is not None:
                self._widget_callback(tuple(new_origin), tuple(new_normal))

        self._plane_widget = self.plotter.add_plane_widget(
            on_move, normal=normal, origin=origin, bounds=self._plane_bounds,
            factor=1.0, color=CUT_PLANE_COLOR, implicit=True, assign_to_axis=None,
            tubing=False, origin_translation=True, outline_translation=False,
            normal_rotation=True, interaction_event="end",
        )
        try:                                        # no box around the widget
            self._plane_widget.OutlineTranslationOff()
            self._plane_widget.GetOutlineProperty().SetOpacity(0.0)
            self._plane_widget.GetSelectedOutlineProperty().SetOpacity(0.0)
        except Exception:
            pass

    def _redraw_resection(self) -> None:
        if not (self._scene_ready and self.isVisible()):
            self._request_render()
            return
        self._safely(lambda: self._draw_resection(render=True))

    def _draw_resection(self, render: bool = True) -> None:
        if self._resection is None:
            return
        self._apply_visibility(render=False)        # hides the uncut liver
        for part, mesh in self._resection.items():
            name = f"resection_{part}"
            self.remove_actor(name)
            if not self._part_visible[part] or mesh.n_points == 0:
                continue
            kwargs = dict(color=RESECTION_COLORS[part])
            if CAP_LABEL_ARRAY in mesh.cell_data:       # cut face in a darker shade
                kwargs = dict(scalars=CAP_LABEL_ARRAY, preference="cell",
                              cmap=[RESECTION_COLORS[part], RESECTION_CAP_COLORS[part]],
                              clim=(0, 1), n_colors=2, show_scalar_bar=False)
            self.plotter.add_mesh(
                mesh, opacity=self._part_opacity[part], smooth_shading=True,
                split_sharp_edges=True, specular=0.15, diffuse=0.9, ambient=0.35,
                name=name, reset_camera=False, render=False, **kwargs,
            )

        self.remove_actor("cut_plane")
        if self._cut_plane is not None and self._plane_visible and self._plane_widget is None:
            origin, normal, size = self._cut_plane
            self.plotter.add_mesh(
                pv.Plane(center=origin, direction=normal, i_size=size, j_size=size),
                color=CUT_PLANE_COLOR, opacity=CUT_PLANE_OPACITY, name="cut_plane",
                reset_camera=False, render=False, lighting=False,
            )
        if render:
            self.plotter.render()

    def shutdown(self) -> None:
        try:
            self.plotter.close()
        except Exception as err:
            logger.warning("Closing the 3D view failed: %s", err)

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._dirty:
            self._request_render()

    ##--------------------------------------------
    def _reset_masks(self) -> None:
        self.masks = {}
        self.visible = set()
        self._meshes.clear()

    def set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def _request_render(self) -> None:
        if not self.isVisible():
            self._dirty = True            # rendered later from showEvent
            return
        self._dirty = False
        if not getattr(self, "_render_queued", False):
            self._render_queued = True
            QTimer.singleShot(0, self.update_display)

    def _safely(self, func) -> None:
        try:
            func()
        except Exception as err:
            logger.exception("3D rendering failed")
            self.set_status(f"3D rendering failed: {type(err).__name__}: {err}")

    def _get_mesh(self, key: str):
        """Build a structure's mesh on first use, then reuse it."""
        if key not in self._meshes:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._meshes[key] = build_mask_mesh(
                    self.masks[key],
                    keep_largest=STRUCTURE_BY_KEY[key].keep_largest,
                )
            finally:
                QApplication.restoreOverrideCursor()
        return self._meshes[key]
    ## RENDER
    # ------------------------------------------------------------- render
    def _clear_scene(self) -> None:
        self._remove_plane_widget()
        self.plotter.clear()
        self.plotter.set_background(BACKGROUND)
        self.plotter.add_axes()
        self._scene_ready = False
        self.plotter.render()

    def update_display(self) -> None:
        """Full rebuild: new volume or new set of masks."""
        self._render_queued = False
        self._safely(self._rebuild_scene)

    def _rebuild_scene(self) -> None:
        self._clear_scene()
        if self.ct_volume is None or not self.masks:
            return

        # Stable bounds from ALL masks (cheap, no meshing) so the box and the
        # camera don't move when structures are toggled.
        all_bounds = [
            b for b in (mask_world_bounds(m.voxel_data, m.spacing_xyz, m.origin, m.direction)
                        for m in self.masks.values()) if b is not None
        ]
        empty_labels = [
            STRUCTURE_BY_KEY[k].label for k, m in self.masks.items()
            if not m.voxel_data.any()
        ]
        if not all_bounds:
            self.set_status("3D: all masks are empty (nothing was found).")
            return

        xmin = min(b[0] for b in all_bounds) - BOX_PADDING
        xmax = max(b[1] for b in all_bounds) + BOX_PADDING
        ymin = min(b[2] for b in all_bounds) - BOX_PADDING
        ymax = max(b[3] for b in all_bounds) + BOX_PADDING
        zmin = min(b[4] for b in all_bounds) - BOX_PADDING
        zmax = max(b[5] for b in all_bounds) + BOX_PADDING

        self.plotter.add_mesh(
            pv.Box(bounds=(xmin, xmax, ymin, ymax, zmin, zmax)),
            style="wireframe", color=BOX_COLOR, line_width=BOX_LINE_WIDTH,
            name="orientation_box", reset_camera=False, render=False,
        )
        self._add_orientation_labels(xmin, xmax, ymin, ymax, zmin, zmax)
        self._apply_visibility(render=False)

        # Camera: from the front (anterior = -Y), a little left and above.
        center = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2])
        dist = 2.2 * max(xmax - xmin, ymax - ymin, zmax - zmin)
        direction = np.array([0.35, -1.0, 0.30])
        direction /= np.linalg.norm(direction)
        self.plotter.camera_position = [
            tuple(center + direction * dist), tuple(center), (0.0, 0.0, 1.0),
        ]
        self._scene_ready = True
        if self._resection is not None:
            self._plane_widget = None             # plotter.clear() dropped it
            self._ensure_plane_widget()
            self._draw_resection(render=False)
            self._draw_flags(render=False)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

        self.set_status(
            "Not found: " + ", ".join(empty_labels) if empty_labels else ""
        )

    def _add_orientation_labels(self, xmin, xmax, ymin, ymax, zmin, zmax) -> None:
        cx, cy, cz = (xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2
        off = LABEL_OFFSET
        # Image coordinates are LPS: +X = Left, +Y = Posterior, +Z = Superior
        labels = [
            ((xmax + off, cy, cz), "L"), ((xmin - off, cy, cz), "R"),
            ((cx, ymax + off, cz), "P"), ((cx, ymin - off, cz), "A"),
            ((cx, cy, zmax + off), "S"), ((cx, cy, zmin - off), "I"),
        ]
        try:  # cosmetic - never let labels break the structures
            self.plotter.add_point_labels(
                pv.PolyData(np.array([p for p, _ in labels], dtype=float)),
                [t for _, t in labels],
                font_size=LABEL_FONT_SIZE, text_color=LABEL_COLOR,
                shape=None, show_points=False, always_visible=True,
                name="orientation_labels", render=False,
            )
        except Exception as err:
            logger.warning("Orientation labels skipped: %s", err)

    def _apply_visibility(self, render: bool = True) -> None:
        """Add/remove actors to match `self.visible`. Does not touch the camera."""
        shown = [k for k in self.visible if self.masks[k].voxel_data.any()]
        others_shown = any(k != "liver" for k in shown)

        if self._resection is not None:
            shown = [k for k in shown if k != "liver"]   # replaced by the cut parts
            others_shown = False

        for key in self.masks:
            if key in shown:
                mesh = self._get_mesh(key)
                if mesh.n_points == 0:
                    continue
                opacity = LIVER_CONTEXT_OPACITY if (key == "liver" and others_shown) else 1.0
                self.plotter.add_mesh(
                    mesh, color=STRUCTURE_BY_KEY[key].color, opacity=opacity,
                    smooth_shading=True, specular=0.15, diffuse=0.9, ambient=0.35,
                    name=key, reset_camera=False, render=False,
                )
            else:
                try:
                    self.plotter.remove_actor(key, render=False)
                except Exception:
                    pass          # actor was never added
        if render:
            self.plotter.render()
