"""
3D viewer pane (PyVista/VTK) that displays ONLY the liver surface.

"""
from __future__ import annotations
import traceback   

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from src.core.stuctures import STRUCTURE_BY_KEY
from src.gui.viewer.cut_tools import FreehandStrokeTool, PlaneDragTool, ScissorsTool
from src.gui.viewer.pane_header import PaneHeader
from src.resection_module.freehand import MIN_TRACE_POINTS, view_direction


LIVER_COLOR = "#d98c7a"        
BACKGROUND = "#e8ebf0"  
LIVER_CONTEXT_OPACITY = 0.30   # liver opacity while other structures are shown        
BOX_COLOR = "magenta"
BOX_LINE_WIDTH = 1.5
BOX_PADDING = 15.0             # mm of padding around the liver bounds
LABEL_COLOR = "magenta"
LABEL_FONT_SIZE = 18
LABEL_OFFSET = 30.0            # mm from the box face to the label

# Resection overlay (plan Stages 3 and 5): the cut, the two liver halves and
# the rim of tissue the user declared too close to the surface.
CUT_SURFACE_COLOR = "#00c2ff"
CUT_SURFACE_OPACITY = 0.35
RESECTED_COLOR = "#b3312c"     # specimen - what is taken away
REMAINING_COLOR = "#2f9e5b"    # future liver remnant
MARGIN_COLOR = "#f0a202"       # the at-risk band around the cut
MARGIN_OPACITY = 0.85          # the halves still have to read through the band
RESECTION_ACTOR_NAMES = {
    "resected": "resected_part",
    "remaining": "remaining_liver",
    "margin": "margin_band",
}
RESECTION_COLORS = {
    "resected": RESECTED_COLOR,
    "remaining": REMAINING_COLOR,
    "margin": MARGIN_COLOR,
}
CUT_SURFACE_ACTOR = "cutting_surface"
LIVER_KEY = "liver"              # replaced by the two halves during a plan
RESECTION_REGIONS = (*RESECTION_ACTOR_NAMES, LIVER_KEY)

# Interactive planning: the trace is the cut surface the user is still drawing,
# so it is drawn in the cut surface's colour.
TRACE_ACTOR = "freehand_trace"
STROKE_ACTOR = "freehand_stroke"
TRACE_LINE_WIDTH = 3.0
TRACE_POINT_SIZE = 12
PLANE_TOOL_HINT = ("Drag the plane to cut. The halves and the numbers follow "
                   "when you release the mouse.")
SCISSORS_HINT = ("Click around the region to take, then press Cut. The island "
                 "goes through the liver along the direction you are looking.")
FREEHAND_HINT = ("Drag across the liver to draw the cut line: it becomes a plane "
                 "swept along the direction you are looking, and the halves "
                 "follow when you release. The other mouse buttons still move "
                 "the view.")

idle_message= "Run Segmentation to see the 3D structures."

def _bbox(binary: np.ndarray):
    #Inclusive voxel bounding box (z0, z1, y0, y1, x0, x1) or None if empty.
    if not np.any(binary):
        return None
    zs=np.flatnonzero(binary.any(axis=(1,2)))
    ys=np.flatnonzero(binary.any(axis=(0,2)))
    xs=np.flatnonzero(binary.any(axis=(0,1)))
    return (zs[0], zs[-1], ys[0], ys[-1], xs[0], xs[-1])
def mask_bounds_mm(volume, mask_zyx):
    """(xmin, xmax, ymin, ymax, zmin, zmax) of a mask in patient mm, or None if empty.

    All eight index-space corners are transformed, so an oblique direction
    matrix widens the box correctly instead of being ignored.
    """
    box = _bbox(np.asarray(mask_zyx) > 0)
    if box is None:
        return None
    z0, z1, y0, y1, x0, x1 = box
    corners = np.array(
        [(x, y, z) for x in (x0, x1 + 1) for y in (y0, y1 + 1) for z in (z0, z1 + 1)],
        dtype=float,
    )
    points = volume.voxel_to_patient(corners)
    return (
        points[:, 0].min(), points[:, 0].max(),
        points[:, 1].min(), points[:, 1].max(),
        points[:, 2].min(), points[:, 2].max(),
    )


def build_mask_mesh(volume, mask_zyx, keep_largest=False):
    """Marching cubes on a (Z, Y, X) mask -> smoothed surface in patient mm.

    Meshing happens in voxel-index space (one unit per voxel), then every
    point is moved with MedicalVolume.voxel_to_patient, which applies spacing,
    origin AND the direction matrix. Returns an empty PolyData for an empty
    mask.
    """
    binary = np.asarray(mask_zyx) > 0
    box = _bbox(binary)
    if box is None:
        return pv.PolyData()  # empty mesh

    z0, z1, y0, y1, x0, x1 = box
    crop = binary[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    crop = np.pad(crop, 1)
    mask_xyz = np.ascontiguousarray(np.transpose(crop, (2, 1, 0)))

    grid = pv.ImageData(
        dimensions=mask_xyz.shape,
        spacing=(1, 1, 1),
        # crop offset, minus 1 voxel for the padding
        origin=(x0 - 1, y0 - 1, z0 - 1),
    )
    grid.point_data["mask"] = mask_xyz.ravel(order="F")
    mesh = grid.contour([0.5], scalars="mask", method="marching_cubes")
    if mesh.n_points == 0:
        return mesh  # empty mesh

    mesh.points = volume.voxel_to_patient(np.asarray(mesh.points, dtype=float))

    if keep_largest:
        mesh = mesh.extract_largest()
    try:
        mesh = mesh.smooth_taubin(n_iter=30, pass_band=0.08)
    except Exception as err:
        print(f"[3D] Smoothing skipped: {err}")
    mesh.compute_normals(inplace=True, auto_orient_normals=False)
    return mesh


def overlay_masks(masks: dict, visibility: dict) -> dict:
    """The voxels each overlay region paints, given which regions are switched on.

    The at-risk rim *replaces* its own tissue inside the two halves rather than
    being painted over them: the band is interior liver, so an actor drawn on top
    of an opaque half is invisible and a coincident face would z-fight. Carving it
    out shows the band's width on the cut surface itself, which is the whole
    point of drawing it.

    `masks` maps region -> MedicalVolume (None where the plan has nothing, e.g. a
    plan cut without a margin). Regions that are off or empty are left out, so
    whatever remains covers the liver exactly once.
    """
    margin = masks.get("margin")
    rim = (np.asarray(margin.voxel_data) > 0
           if margin is not None and visibility.get("margin") else None)

    drawn = {}
    for region, mask in masks.items():
        if mask is None or not visibility.get(region):
            continue
        data = np.asarray(mask.voxel_data) > 0
        if region != "margin" and rim is not None:
            data = data & ~rim
        drawn[region] = data
    return drawn


def build_cutting_plane_mesh(point, normal, bounds, padding: float = 20.0):
    """A rectangular surface at the cut, big enough to cross the whole scene.

    `point` / `normal` are patient millimetres (the CuttingPlane's own frame),
    so the actor is exactly the plane the voxel classification used.
    """
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    point = np.asarray(point, dtype=float)

    extent = max(float(max(b[1] - b[0] for b in _as_bounds(bounds))) + padding,
                 padding)
    return pv.Plane(center=point.tolist(), direction=normal.tolist(),
                    i_size=extent, j_size=extent, i_resolution=1, j_resolution=1)


def _as_bounds(bounds):
    """Accept (xmin, xmax, ...) or None and return the three (lo, hi) pairs."""
    if bounds is None:
        return ((-50.0, 50.0), (-50.0, 50.0), (-50.0, 50.0))
    return ((bounds[0], bounds[1]), (bounds[2], bounds[3]), (bounds[4], bounds[5]))


def build_trace_mesh(points, close: bool = True):
    """The picked points of a freehand gesture, joined into the line they trace.

    Patient millimetres, straight from the picker and deliberately unsmoothed:
    showing the gap the hand left is how the user knows where the gesture still
    has to go. `SplineCut` and the plane fit do the smoothing once it is over.

    `close` is what separates the two gestures: a traced loop joins back to its
    first click, a dragged line does not. Fewer than two points is not a line,
    so there is nothing to draw.
    """
    traced = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(traced) < 2:
        return pv.PolyData()

    indices = np.arange(len(traced))
    if close and len(traced) > 2:
        # Every click joins to the next and the last joins back to the first, so
        # a loop of four clicks reads as four edges. Two clicks cannot close.
        pairs = np.column_stack([indices, np.roll(indices, -1)])
    else:
        pairs = np.column_stack([indices[:-1], indices[1:]])
    return pv.PolyData(traced, lines=np.column_stack([
        np.full(len(pairs), 2, dtype=np.int64), pairs]).ravel())


class VolumeViewer3D(QWidget):
    """GPU-accelerated 3D view showing only the liver surface."""

    # Three ways to place a cut with the mouse instead of the sliders (plan §7's
    # interactive goal). All of them report patient millimetres and nothing
    # else: what a plane, a loop or a line means for the plan is the resection
    # module's business.
    plane_dragged = Signal(object)     # (point, normal), while the widget moves
    plane_placed = Signal(object)      # (point, normal), when the mouse comes up
    trace_finished = Signal(object)    # (points, normal), when the user cuts
    stroke_finished = Signal(object)   # (points, normal), when the drag ends

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ct_volume = None
        self.masks = {}            # key -> MedicalVolume
        self.visible = set()
        self._meshes = {}          # key -> PolyData (cache)
        self._resection_meshes = {}  # region -> PolyData (cache)
        self._resection = None     # region -> MedicalVolume of the plan
        self._resection_visible = {"resected": True, "remaining": True,
                                   "margin": True, "liver": False}
        self._cut_surface = None   # PolyData of the cutting surface, patient mm
        self._scene_bounds = None
        self._scene_ready = False
        self._dirty = False
        self._trace = []           # clicked surface points, patient mm
        self._stroke = ()          # the line being dragged, patient mm
        self._cut_source = None    # MainWindow's way of saying "start from here"
        self._build_ui()
        self._plane_tool = PlaneDragTool(self.plotter, parent=self)
        self._scissors = ScissorsTool(self.plotter, parent=self)
        self._stroke_tool = FreehandStrokeTool(self.plotter, parent=self)
        self._plane_tool.dragged.connect(self._on_plane_dragged)
        self._plane_tool.released.connect(self._on_plane_released)
        self._scissors.clicked.connect(self._on_surface_clicked)
        self._stroke_tool.progressed.connect(self._show_stroke)
        self._stroke_tool.finished.connect(self._on_stroke_finished)
        self._stroke_tool.cancelled.connect(self._drop_stroke)
        self._refresh_tool_buttons()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.header = PaneHeader("three_d", letters="")
        layout.addWidget(self.header)

        self.status = QLabel(idle_message)
        self.status.setWordWrap(True)
        self.status.setStyleSheet(
            "background:#f4f4f4; color:#333; padding:4px; font-size:11px;"
        )
        layout.addWidget(self.status)

        self.tools = QWidget()
        tools_layout = QHBoxLayout(self.tools)
        tools_layout.setContentsMargins(4, 2, 4, 2)
        tools_layout.setSpacing(6)
        self.plane_button = QPushButton("Drag plane")
        self.plane_button.setCheckable(True)
        self.plane_button.setToolTip(PLANE_TOOL_HINT)
        self.plane_button.toggled.connect(self._on_plane_button)
        self.scissors_button = QPushButton("Scissors")
        self.scissors_button.setCheckable(True)
        self.scissors_button.setToolTip(SCISSORS_HINT)
        self.scissors_button.toggled.connect(self._on_scissors_button)
        self.freehand_button = QPushButton("Freehand line")
        self.freehand_button.setCheckable(True)
        self.freehand_button.setToolTip(FREEHAND_HINT)
        self.freehand_button.toggled.connect(self._on_freehand_button)
        self.cut_button = QPushButton("Cut")
        self.cut_button.clicked.connect(self._on_cut_clicked)
        self.cut_button.setVisible(False)
        self.clear_trace_button = QPushButton("Clear")
        self.clear_trace_button.clicked.connect(self.clear_trace)
        self.clear_trace_button.setVisible(False)
        for button in (self.plane_button, self.scissors_button,
                       self.freehand_button, self.cut_button,
                       self.clear_trace_button):
            button.setFixedHeight(22)
            tools_layout.addWidget(button)
        tools_layout.addStretch(1)
        layout.addWidget(self.tools)

        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor, 1)

        self.plotter.set_background(BACKGROUND)
       # self.plotter.add_axes()   --- not added

    # ------------------------------------------------------------- the tools
    def set_tools_available(self, available: bool) -> None:
        """The tools need a liver to grab: no case, no mouse planning."""
        self.tools.setVisible(bool(available))
        self._refresh_tool_buttons()

    def start_plane_tool(self, point, normal) -> None:
        """Hand the mouse to the plane widget, which sits on the current cut."""
        if self._scene_bounds is None:
            return
        self.scissors_button.setChecked(False)
        self.plane_button.setChecked(True)
        self._plane_tool.start(self._scene_bounds, point, normal)
        self._set_status(PLANE_TOOL_HINT)
        # The widget draws the plane itself and two coincident planes z-fight,
        # so the mesh version of the cut surface steps aside while it is active.
        self._refresh_resection()

    def stop_tools(self) -> None:
        """Give the mouse back to the camera. The trace stays on screen."""
        self.plane_button.setChecked(False)
        self.scissors_button.setChecked(False)
        self.freehand_button.setChecked(False)

    def clear_trace(self) -> None:
        """Forget the clicks; the loop the user was drawing is not a cut yet."""
        self._drop_trace()
        self.plotter.render()
        self._refresh_tool_buttons()

    def _drop_trace(self) -> None:
        """Forget the clicks quietly: a scene that is being replaced has no user."""
        self._trace = []
        self._remove_actor(TRACE_ACTOR)

    def set_cut_source(self, source) -> None:
        """A callable returning the cut the tools start from, or None.

        The pane must not learn what a `Cut` is, but a new one has to begin from
        somewhere, and MainWindow is the only object that knows both sides.
        """
        self._cut_source = source

    def _on_plane_button(self, checked: bool) -> None:
        if not checked:
            self._plane_tool.stop()
            self._set_status("")
            self._refresh_resection()      # the drawn surface shows again
            return
        self.scissors_button.setChecked(False)
        self.freehand_button.setChecked(False)
        cut = self._cut_source() if self._cut_source is not None else None
        if cut is None:
            return                         # nothing to grab: stay unchecked
        self.start_plane_tool(*cut.frame())

    def _on_scissors_button(self, checked: bool) -> None:
        if checked:
            self.plane_button.setChecked(False)
            self.freehand_button.setChecked(False)
            self._scissors.start()
            self._set_status(SCISSORS_HINT)
        else:
            self._scissors.stop()
            self._set_status("")
        self._refresh_tool_buttons()

    def _on_freehand_button(self, checked: bool) -> None:
        if checked:
            self.plane_button.setChecked(False)
            self.scissors_button.setChecked(False)
            self._stroke_tool.start(self._tissue_actors)
            self._set_status(FREEHAND_HINT)
        else:
            self._stroke_tool.stop()
            self._set_status("")
        self._refresh_tool_buttons()

    def _tissue_actors(self) -> list:
        """The surfaces a line may be drawn on: anatomy, not the drawing aids.

        The picker is told these in VTK's own pick list, so the box, the
        orientation labels and the line already being dragged cannot answer a
        hit - and a point picked off one of them would not be on the liver.
        """
        names = set(self.visible) & set(self.masks)
        if self._resection:
            names |= {RESECTION_ACTOR_NAMES[region]
                      for region, shown in self._resection_visible.items()
                      if shown and self._resection.get(region) is not None}
        return [actor for name, actor in self.plotter.actors.items()
                if name in names]

    def _show_stroke(self, points) -> None:
        """Draw the line as far as it has gone, so the hand sees its own stroke."""
        self._stroke = tuple(points)
        if len(self._stroke) < 2:
            self._drop_stroke(render=False)
            return
        self.plotter.add_mesh(
            build_trace_mesh(self._stroke, close=False), color=CUT_SURFACE_COLOR,
            line_width=TRACE_LINE_WIDTH, name=STROKE_ACTOR,
            reset_camera=False, pickable=False,
        )

    def _on_stroke_finished(self, points) -> None:
        """The mouse came up: hand the line over, then clear it off the scene.

        What the line means - a plane, and which side of it goes - is decided by
        `resection_module.freehand`, so a stroke that is too short or too wobbly
        to be a line comes back to the pane as a refusal, and the surface the
        plan already had stays where it was.
        """
        self._drop_stroke(render=False)
        if not points:
            return                         # the drag never touched the liver
        camera = self.plotter.camera
        self.stroke_finished.emit(
            (tuple(points), view_direction(camera.position, camera.focal_point)))

    def _drop_stroke(self, render: bool = True) -> None:
        """Forget the line being dragged: it belongs to this gesture only."""
        self._stroke = ()
        self._remove_actor(STROKE_ACTOR)
        if render:
            self.plotter.render()

    def _on_plane_dragged(self, plane) -> None:
        self.plane_dragged.emit(plane)

    def _on_plane_released(self, plane) -> None:
        self.plane_placed.emit(plane)

    def _on_surface_clicked(self, point) -> None:
        self._trace.append(tuple(float(v) for v in point))
        self.plotter.add_mesh(
            build_trace_mesh(self._trace), color=CUT_SURFACE_COLOR,
            line_width=TRACE_LINE_WIDTH, point_size=TRACE_POINT_SIZE,
            render_points_as_spheres=True, name=TRACE_ACTOR,
            reset_camera=False, pickable=False,
        )
        self._refresh_tool_buttons()

    def _on_cut_clicked(self) -> None:
        camera = self.plotter.camera
        self.trace_finished.emit(
            (tuple(self._trace), view_direction(camera.position,
                                                camera.focal_point)))
        self.clear_trace()
        self.scissors_button.setChecked(False)

    def _refresh_tool_buttons(self) -> None:
        """What the mouse may do depends on whether there is a scene to grab."""
        ready = self._scene_ready
        self.plane_button.setEnabled(ready)
        self.scissors_button.setEnabled(ready)
        self.freehand_button.setEnabled(ready)
        tracing = bool(self._trace)
        self.cut_button.setVisible(tracing)
        self.clear_trace_button.setVisible(tracing)
        self.cut_button.setEnabled(len(self._trace) >= MIN_TRACE_POINTS)

    def set_volume(self, volume) -> None:
        """Kept for API compatibility — the CT itself is not rendered."""
        self.ct_volume = volume
        self._reset_masks()
        self._set_status(idle_message)
        self._request_render()

    def set_masks(self, masks: dict, visible_keys) -> None:
        """Show a new set of structures: any resection plan belongs to the old ones."""
        self.masks = dict(masks)
        self.visible = set(visible_keys) & set(self.masks)
        self._meshes.clear()
        self._resection_meshes.clear()
        self._resection = None
        self._cut_surface = None
        self.stop_tools()
        self._drop_trace()
        self._request_render()

    # ------------------------------------------------------------ resection
    def show_cut_surface(self, surface) -> None:
        """Draw the cutting surface; None or clear_resection() removes it."""
        self._cut_surface = surface
        self._refresh_resection()

    def show_resection(self, resected, remaining, visibility=None,
                       margin_band=None) -> None:
        """Display the specimen and the future liver remnant as separate surfaces.

        `margin_band` is the Stage 5 rim: liver tissue the user has declared too
        close to the surface. It is carved out of whichever half contains it, so
        the width of the band shows on the cut face itself.
        """
        self._resection = {"resected": resected, "remaining": remaining,
                           "margin": margin_band}
        self._resection_meshes.clear()
        if visibility:
            self._resection_visible.update(visibility)
        self._refresh_resection()

    def set_resection_visible(self, region: str, visible: bool) -> None:
        """Show or hide one overlay region (see RESECTION_REGIONS)."""
        if region not in RESECTION_REGIONS:
            return
        self._resection_visible[region] = bool(visible)
        self._refresh_resection()

    def clear_resection(self) -> None:
        self._resection = None
        self._resection_meshes.clear()
        self._cut_surface = None
        self._refresh_resection()

    def _refresh_resection(self) -> None:
        """Redraw the overlays only: the camera and the other structures stay put."""
        if self._scene_ready and self.isVisible():
            self._safely(self._apply_overlay)
        else:
            self._dirty = True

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

    def clear_masks(self) -> None:
        self._reset_masks()
        self._set_status(idle_message)
        self._request_render()
    def shutdown(self) -> None:
        self.stop_tools()
        try:
            self.plotter.close()
        except Exception as err:
            print(f"[3D] Plotter close failed: {err}")
 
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
        self._resection_meshes.clear()
        self._resection = None
        self._cut_surface = None
        self._scene_bounds = None
        self.stop_tools()
        self._drop_trace()
 
    def _set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))
 
    def _request_render(self) -> None:
        if not self.isVisible():
            self._dirty = True            # rendered later from showEvent
            return
        self._dirty = False
        QTimer.singleShot(0, self.update_display)
 
    def _safely(self, func) -> None:
        try:
            func()
        except Exception as err:
            traceback.print_exc()
            self._set_status(f"3D rendering failed: {type(err).__name__}: {err}")

    def _remove_actor(self, name: str) -> None:
        try:
            self.plotter.remove_actor(name, render=False)
        except Exception:
            pass                   # actor was never added
 
    def _get_mesh(self, key: str):
        """Build a structure's mesh on first use, then reuse it."""
        if key not in self._meshes:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._meshes[key] = build_mask_mesh(
                    self.ct_volume,
                    self.masks[key].voxel_data,
                    keep_largest=STRUCTURE_BY_KEY[key].keep_largest,
                )
            finally:
                QApplication.restoreOverrideCursor()
        return self._meshes[key]
    ## RENDER
    # ------------------------------------------------------------- render
    def _clear_scene(self) -> None:
        self.plotter.clear()
        self.plotter.set_background(BACKGROUND)
        self.plotter.add_axes()
        self._scene_ready = False
        self._refresh_tool_buttons()
        self.plotter.render()
    def update_display(self) -> None:
        """Full rebuild: new volume or new set of masks."""
        self._safely(self._rebuild_scene)
 
    def _rebuild_scene(self) -> None:
        # A widget and a trace belong to the scene they were placed in, so a
        # rebuild always starts from the camera owning the mouse again.
        self.stop_tools()
        self._drop_trace()
        self._clear_scene()
        if self.ct_volume is None or not self.masks:
            return
 
        # Stable bounds from ALL masks (cheap, no meshing) so the box and the
        # camera don't move when structures are toggled.
        all_bounds = [
            b for b in (mask_bounds_mm(self.ct_volume, m.voxel_data)
                        for m in self.masks.values()) if b is not None
        ]
        empty_labels = [
            STRUCTURE_BY_KEY[k].label for k, m in self.masks.items()
            if not m.voxel_data.any()
        ]
        if not all_bounds:
            self._set_status("3D: all masks are empty (nothing was found).")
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
        self._scene_bounds = (xmin, xmax, ymin, ymax, zmin, zmax)
        self._apply_visibility(render=False)
        self._apply_resection(render=False)
 
        # Camera: from the front (anterior = -Y), a little left and above.
        center = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2])
        dist = 2.2 * max(xmax - xmin, ymax - ymin, zmax - zmin)
        direction = np.array([0.35, -1.0, 0.30])
        direction /= np.linalg.norm(direction)
        self.plotter.camera_position = [
            tuple(center + direction * dist), tuple(center), (0.0, 0.0, 1.0),
        ]
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()
 
        self._scene_ready = True
        self._refresh_tool_buttons()
        self._set_status(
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
            print(f"[3D] Orientation labels skipped: {err}")
 
    def _apply_visibility(self, render: bool = True) -> None:
        """Add/remove actors to match `self.visible`. Does not touch the camera."""
        shown = [k for k in self.visible if self.masks[k].voxel_data.any()]
        others_shown = any(k != LIVER_KEY for k in shown)
        if self._resection and not self._resection_visible[LIVER_KEY]:
            # the two halves ARE the liver now - drawing it too would bury them
            shown = [k for k in shown if k != LIVER_KEY]
 
        for key in self.masks:
            if key in shown:
                mesh = self._get_mesh(key)
                if mesh.n_points == 0:
                    continue
                opacity = (
                    LIVER_CONTEXT_OPACITY if (key == LIVER_KEY and others_shown) else 1.0
                )
                self.plotter.add_mesh(
                    mesh, color=STRUCTURE_BY_KEY[key].color, opacity=opacity,
                    smooth_shading=True, specular=0.15, diffuse=0.9, ambient=0.35,
                    name=key, reset_camera=False, render=False,
                )
            else:
                self._remove_actor(key)
        if render:
            self.plotter.render()

    def _apply_overlay(self) -> None:
        """Re-apply structures and resection together (the liver may come back)."""
        self._apply_visibility(render=False)
        self._apply_resection(render=True)

    def _apply_resection(self, render: bool = True) -> None:
        """Add/remove the specimen, the remnant, the margin band and the surface.

        Like `_apply_visibility` this never touches the camera, so the plan can
        be updated while the user rotates the scene.
        """
        drawn = overlay_masks(self._resection or {}, self._resection_visible)
        rim_carved = self._resection_visible["margin"]

        for region, name in RESECTION_ACTOR_NAMES.items():
            data = drawn.get(region)
            if data is None:
                self._remove_actor(name)
                continue
            mesh = self._resection_mesh((region, rim_carved), data)
            if mesh.n_points == 0:
                self._remove_actor(name)
                continue
            self.plotter.add_mesh(
                mesh,
                color=RESECTION_COLORS[region],
                opacity=MARGIN_OPACITY if region == "margin" else 1.0,
                smooth_shading=True, specular=0.15,
                diffuse=0.9, ambient=0.35,
                name=name, reset_camera=False, render=False,
            )

        if self._cut_surface is None or self._plane_tool.active \
                or self._cut_surface.n_points == 0:
            # While the widget is in the scene it *is* the cutting plane, drawn
            # in the same patient millimetres the voxel maths uses. An empty mesh
            # is not drawable either: `add_mesh` raises, and an exception here
            # would leave the scene unfinished and its tools switched off.
            self._remove_actor(CUT_SURFACE_ACTOR)
        else:
            self.plotter.add_mesh(
                self._cut_surface,
                color=CUT_SURFACE_COLOR, opacity=CUT_SURFACE_OPACITY,
                show_edges=True, line_width=2.0,
                name=CUT_SURFACE_ACTOR, reset_camera=False, render=False,
            )
        if render:
            self.plotter.render()

    def _resection_mesh(self, key, display_zyx):
        """Mesh one display array once per plan; the cache clears when the plan does.

        Besides the plan itself, the only thing that changes what a half looks
        like is whether the rim is carved out of it, so that boolean completes
        the cache key and a toggled margin overlay cannot reuse a stale surface.
        """
        if key not in self._resection_meshes:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._resection_meshes[key] = build_mask_mesh(
                    self.ct_volume, display_zyx
                )
            finally:
                QApplication.restoreOverrideCursor()
        return self._resection_meshes[key]