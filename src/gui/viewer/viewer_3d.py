"""
3D viewer pane (PyVista/VTK) that displays ONLY the liver surface.

"""
from __future__ import annotations
import traceback   

import numpy as np
import pyvista as pv
import vtk
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
from src.core.stuctures import STRUCTURE_BY_KEY
from src.gui.viewer.pane_header import PaneHeader
from src.mesh_module import (SurfaceOptions, build_surface_from_volume,
                              mask_world_bounds, prepare_mask_volume,
                              validate_surface)
from src.resection_module import CAP_LABEL_ARRAY
from src.resection_module.freehand import display_ray


LIVER_COLOR = "#d98c7a"        
BACKGROUND = "#e8ebf0"  
LIVER_CONTEXT_OPACITY = 0.30   # liver opacity while other structures are shown        
BOX_COLOR = "magenta"
BOX_LINE_WIDTH = 1.5
BOX_PADDING = 15.0             # mm of padding around the liver bounds
LABEL_COLOR = "magenta"
LABEL_FONT_SIZE = 18
LABEL_OFFSET = 30.0            # mm from the box face to the label

idle_message= "Run Segmentation to see the 3D structures."

# Virtual resection display
RESECTION_COLORS = {"retained": "#d98c7a", "removed": "#6b8fd6"}
RESECTION_CAP_COLORS = {"retained": "#8c3f2e", "removed": "#2f4f8f"}   # cut face
CUT_PLANE_COLOR = "#ffd60a"
CUT_PLANE_OPACITY = 0.25
CONTOUR_COLOR = "#e11d48"
STROKE_COLOR = "#facc15"
CUT_SURFACE_COLOR = "#ffd60a"
CONTOUR_LIFT_MM = 0.4          # draw lines slightly toward the camera (no z-fighting)
STROKE_MIN_STEP_MM = 0.5
BRUSH_COLORS = {"cut": "#ef4444", "restore": "#22c55e"}
BRUSH_MIN_MM, BRUSH_MAX_MM = 1.0, 40.0
DEPTH_MAX_MM = 80.0
WHEEL_FACTOR = 1.1

def mask_bounds_mm(mask_zyx, spacing_xyz, origin_xyz, direction=None):
    """(xmin, xmax, ymin, ymax, zmin, zmax) of a mask in mm, or None if empty.

    Voxel-edge bounds in patient space; honours the direction matrix.
    """
    return mask_world_bounds(mask_zyx, spacing_xyz, origin_xyz, direction
                             if direction is not None else np.eye(3).ravel())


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
        print(f"[3D] {mesh.n_cells:,} triangles, {state}, "
              f"{report.signed_volume_ml:.1f} mL")
    return mesh

class VolumeViewer3D(QWidget):
    """GPU-accelerated 3D view showing only the liver surface."""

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
        # freehand drawing state
        self._fh_caster = None
        self._fh_on_finished = None
        self._fh_observers = []
        self._fh_stroke = None                       # list of hit points while the button is down
        self._fh_direction = None
        # brush state (see "brush" section)
        self._brush = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.header = PaneHeader("three_d", letters="")
        layout.addWidget(self.header)

        self.status = QLabel(idle_message)
        self.status.setWordWrap
        self.status.setStyleSheet(
            "background:#f4f4f4; color:#333; padding:4px; font-size:11px;"
        )
        layout.addWidget(self.status)

        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor, 1)

        self.plotter.set_background(BACKGROUND)
       # self.plotter.add_axes()   --- not added

    def set_volume(self, volume) -> None:
        """Kept for API compatibility — the CT itself is not rendered."""
        self.ct_volume = volume
        self._reset_masks()
        self._set_status(idle_message)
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
        self._set_status(idle_message)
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

    # ------------------------------------------------------------ freehand
    @property
    def drawing(self) -> bool:
        return bool(self._fh_observers)

    def start_freehand(self, caster, on_finished) -> None:
        """Left-drag draws on the surface; right / middle / wheel still move the camera.

        Every mouse position is turned into a camera ray and cast onto the
        surface (caster.cast). On release, on_finished(points, view_direction)
        is called with the hit points of the stroke.
        """
        self.stop_freehand()
        self.stop_brush()
        self._fh_caster, self._fh_on_finished = caster, on_finished
        iren = self.plotter.iren.interactor
        for event, handler in (("LeftButtonPressEvent", self._fh_press),
                               ("MouseMoveEvent", self._fh_move),
                               ("LeftButtonReleaseEvent", self._fh_release)):
            tag = iren.AddObserver(event, handler, 10.0)    # before the camera style
            self._fh_observers.append(tag)
        self._set_status("Draw: hold the LEFT button and trace a closed loop on the liver. "
                         "Right/middle button and wheel still move the camera.")

    def stop_freehand(self) -> None:
        iren = self.plotter.iren.interactor
        for tag in self._fh_observers:
            iren.RemoveObserver(tag)
        self._fh_observers = []
        self._fh_stroke = None
        self._remove_actor("freehand_stroke")
        if self.status.text().startswith("Draw:"):
            self._set_status("")

    def _fh_consume(self, obj):
        """Stop the event here, so the camera does not rotate while drawing."""
        for tag in self._fh_observers:
            command = obj.GetCommand(tag)
            if command is not None:
                command.SetAbortFlag(1)

    def _fh_hit(self):
        x, y = self.plotter.iren.interactor.GetEventPosition()
        near, far = display_ray(self.plotter.renderer, x, y)
        return self._fh_caster.cast(near, far)

    def _fh_press(self, obj, _event):
        self._fh_consume(obj)
        self._fh_stroke = []
        self._fh_direction = tuple(self.plotter.camera.GetDirectionOfProjection())
        self._remove_actor("freehand_stroke")
        self._fh_add(self._fh_hit())

    def _fh_move(self, obj, _event):
        if self._fh_stroke is None:
            return                                   # not drawing: normal hover
        self._fh_consume(obj)
        self._fh_add(self._fh_hit())

    def _fh_release(self, obj, _event):
        if self._fh_stroke is None:
            return
        self._fh_consume(obj)
        stroke, self._fh_stroke = self._fh_stroke, None
        self._remove_actor("freehand_stroke")
        if self._fh_on_finished is not None:
            self._fh_on_finished(np.asarray(stroke, float).reshape(-1, 3), self._fh_direction)

    def _fh_add(self, hit):
        if hit is None:
            return                                   # ray missed the liver
        if self._fh_stroke and np.linalg.norm(hit - self._fh_stroke[-1]) < STROKE_MIN_STEP_MM:
            return
        self._fh_stroke.append(hit)
        if len(self._fh_stroke) >= 2:
            pts = np.asarray(self._fh_stroke) - CONTOUR_LIFT_MM * np.asarray(self._fh_direction)
            self.plotter.add_mesh(
                pv.lines_from_points(pts), color=STROKE_COLOR, line_width=4,
                render_lines_as_tubes=True, name="freehand_stroke", lighting=False,
                reset_camera=False, render=False, pickable=False)
        self.plotter.render()

    def show_contour(self, points=None, direction=None, valid=True) -> None:
        """Closed contour on the surface (None = remove)."""
        self._remove_actor("freehand_contour")
        if points is not None and len(points) >= 2:
            lift = 0.0 if direction is None else CONTOUR_LIFT_MM * np.asarray(direction)
            pts = np.asarray(points) - lift
            self.plotter.add_mesh(
                pv.lines_from_points(np.vstack([pts, pts[:1]])),
                color=CONTOUR_COLOR if valid else "#9ca3af", line_width=5,
                render_lines_as_tubes=True, name="freehand_contour", lighting=False,
                reset_camera=False, render=False, pickable=False)
        self.plotter.render()

    def show_cut_surface(self, poly=None, opacity=0.55) -> None:
        self._remove_actor("freehand_cut_surface")
        if poly is not None and poly.GetNumberOfPoints():
            self.plotter.add_mesh(
                pv.wrap(poly), color=CUT_SURFACE_COLOR, opacity=opacity,
                name="freehand_cut_surface", smooth_shading=False,
                reset_camera=False, render=False, pickable=False)
        self.plotter.render()

    def clear_cut_plane(self) -> None:
        self._cut_plane = None
        self._remove_actor("cut_plane")
        self.plotter.render()

    # ------------------------------------------------------------ brush
    @property
    def brushing(self) -> bool:
        return self._brush is not None

    def start_brush(self, radius, depth, mode, on_stroke, on_radius=None, on_depth=None):
        """3D brush: left-drag cuts/restores, wheel = radius, Ctrl+wheel = depth.

        Picking uses vtkCellPicker on the displayed remnant (and, in restore
        mode, the removed part). on_stroke(points, directions) is called on
        release with the picked points and the viewing ray of each.
        """
        self.stop_freehand()
        self.stop_brush()
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.PickFromListOn()
        self._brush = dict(radius=float(radius), depth=float(depth), mode=mode,
                           on_stroke=on_stroke, on_radius=on_radius, on_depth=on_depth,
                           picker=picker, locators={}, observers=[], pressing=False,
                           points=[], dirs=[], last_hit=None)
        iren = self.plotter.iren.interactor
        for event, handler in (("LeftButtonPressEvent", self._br_press),
                               ("MouseMoveEvent", self._br_move),
                               ("LeftButtonReleaseEvent", self._br_release),
                               ("MouseWheelForwardEvent", self._br_wheel),
                               ("MouseWheelBackwardEvent", self._br_wheel),
                               ("LeaveEvent", self._br_leave)):
            self._brush["observers"].append(iren.AddObserver(event, handler, 10.0))
        self._set_status("Brush: LEFT-drag cuts · wheel = radius · Ctrl+wheel = depth · "
                         "Ctrl+Z = undo · right/middle button moves the camera")

    def set_brush(self, radius=None, depth=None, mode=None) -> None:
        b = self._brush
        if b is None:
            return
        if radius is not None:
            b["radius"] = float(np.clip(radius, BRUSH_MIN_MM, BRUSH_MAX_MM))
        if depth is not None:
            b["depth"] = float(np.clip(depth, 0.0, DEPTH_MAX_MM))
        if mode is not None:
            b["mode"] = mode
        self._br_update_cursor(b["last_hit"])
        self.plotter.render()

    def stop_brush(self) -> None:
        if self._brush is None:
            return
        iren = self.plotter.iren.interactor
        for tag in self._brush["observers"]:
            iren.RemoveObserver(tag)
        self._brush = None
        for name in ("brush_cursor", "brush_depth", "brush_trail"):
            self._remove_actor(name)
        if self.status.text().startswith("Brush:"):
            self._set_status("")
        self.plotter.render()

    def _br_consume(self, obj):
        for tag in self._brush["observers"]:
            command = obj.GetCommand(tag)
            if command is not None:
                command.SetAbortFlag(1)

    def _br_targets(self):
        names = ["resection_retained"]
        if self._brush["mode"] == "restore":
            names.append("resection_removed")       # paint back onto the removed part
        return [self.plotter.actors[n] for n in names if n in self.plotter.actors]

    def brush_pick(self, x, y):
        """vtkCellPicker at display (x, y) -> (point, ray direction) or None."""
        b = self._brush
        picker = b["picker"]
        picker.InitializePickList()
        datasets = {}
        for actor in self._br_targets():
            picker.AddPickList(actor)
            ds = actor.GetMapper().GetInput()
            datasets[id(ds)] = ds
        # one cell locator per displayed mesh (rebuilt only when the mesh changes)
        if set(b["locators"]) != set(datasets):
            picker.RemoveAllLocators()
            b["locators"] = {}
            for key, ds in datasets.items():
                loc = vtk.vtkStaticCellLocator()
                loc.SetDataSet(ds)
                loc.BuildLocator()
                picker.AddLocator(loc)
                b["locators"][key] = loc
        if not datasets or not picker.Pick(float(x), float(y), 0.0, self.plotter.renderer):
            return None
        if picker.GetCellId() < 0:
            return None
        point = np.asarray(picker.GetPickPosition(), float)
        cam = self.plotter.camera
        if cam.GetParallelProjection():
            direction = np.asarray(cam.GetDirectionOfProjection(), float)
        else:
            direction = point - np.asarray(cam.GetPosition(), float)
        return point, direction / np.linalg.norm(direction)

    def _br_hit(self):
        x, y = self.plotter.iren.interactor.GetEventPosition()
        return self.brush_pick(x, y)

    def _br_update_cursor(self, hit):
        b = self._brush
        cursor = self.plotter.actors.get("brush_cursor")
        if cursor is None:
            cursor = self.plotter.add_mesh(
                pv.Sphere(radius=1.0, theta_resolution=24, phi_resolution=16),
                color=BRUSH_COLORS[b["mode"]], opacity=0.35, name="brush_cursor",
                pickable=False, reset_camera=False, render=False, lighting=True)
            line = pv.Line((0, 0, 0), (0, 0, 1))
            self._brush_line = line
            self.plotter.add_mesh(line, color=BRUSH_COLORS[b["mode"]], line_width=3,
                                  name="brush_depth", pickable=False, reset_camera=False,
                                  render=False, lighting=False)
        depth_actor = self.plotter.actors.get("brush_depth")
        color = pv.Color(BRUSH_COLORS[b["mode"]]).float_rgb
        for actor in (cursor, depth_actor):
            if actor is not None:
                actor.GetProperty().SetColor(color)
                actor.SetVisibility(hit is not None)
        if hit is None:
            return
        point, direction = hit
        cursor.SetPosition(*point)
        cursor.SetScale(b["radius"])
        self._brush_line.points = np.array([point, point + b["depth"] * direction])
        self._brush_line.Modified()

    def _br_update_trail(self):
        b = self._brush
        self._remove_actor("brush_trail")
        if b["points"]:
            pts = np.asarray(b["points"])
            trail = pv.PolyData(pts).glyph(
                geom=pv.Sphere(radius=b["radius"], theta_resolution=12, phi_resolution=8),
                scale=False, orient=False)
            self.plotter.add_mesh(trail, color=BRUSH_COLORS[b["mode"]], opacity=0.25,
                                  name="brush_trail", pickable=False, reset_camera=False,
                                  render=False)

    def _br_add_sample(self, hit):
        b = self._brush
        point, direction = hit
        if b["points"] and np.linalg.norm(point - b["points"][-1]) < 0.25 * b["radius"]:
            return
        b["points"].append(point)
        b["dirs"].append(direction)
        self._br_update_trail()

    def _br_move(self, obj, _event):
        b = self._brush
        if b is None:
            return
        hit = self._br_hit()
        b["last_hit"] = hit
        if b["pressing"]:
            self._br_consume(obj)
            if hit is not None:
                self._br_add_sample(hit)
        self._br_update_cursor(hit)
        self.plotter.render()

    def _br_press(self, obj, _event):
        b = self._brush
        self._br_consume(obj)
        b["pressing"], b["points"], b["dirs"] = True, [], []
        hit = self._br_hit()
        b["last_hit"] = hit
        if hit is not None:
            self._br_add_sample(hit)
        self._br_update_cursor(hit)
        self.plotter.render()

    def _br_release(self, obj, _event):
        b = self._brush
        if not b["pressing"]:
            return
        self._br_consume(obj)
        b["pressing"] = False
        points, dirs = b["points"], b["dirs"]
        b["points"], b["dirs"] = [], []
        if points:
            b["on_stroke"](np.asarray(points), np.asarray(dirs))
        if self._brush is not None:                   # callback may have stopped the brush
            self._remove_actor("brush_trail")
            self._br_update_cursor(self._br_hit())
            self.plotter.render()

    def _br_wheel(self, obj, event):
        b = self._brush
        self._br_consume(obj)
        factor = WHEEL_FACTOR if event == "MouseWheelForwardEvent" else 1.0 / WHEEL_FACTOR
        # values are rounded to 0.1 mm so the cursor, the spin boxes and the
        # stroke all use exactly the same size
        if obj.GetControlKey():
            step = max(abs(b["depth"] * (factor - 1.0)), 1.0)
            self.set_brush(depth=round(b["depth"] + (step if factor > 1 else -step), 1))
            if b["on_depth"]:
                b["on_depth"](b["depth"])
        else:
            self.set_brush(radius=round(b["radius"] * factor, 1))
            if b["on_radius"]:
                b["on_radius"](b["radius"])

    def _br_leave(self, _obj, _event):
        if self._brush is not None:
            self._brush["last_hit"] = None
            self._br_update_cursor(None)
            self.plotter.render()

    def clear_resection(self) -> None:
        self.stop_brush()
        self.stop_freehand()
        for name in ("freehand_contour", "freehand_cut_surface"):
            self._remove_actor(name)
        self._resection = None
        self._cut_plane = None
        self._widget_callback = None
        self._remove_plane_widget()
        for name in ("resection_retained", "resection_removed", "cut_plane"):
            self._remove_actor(name)
        if self._scene_ready:
            self._safely(self._apply_visibility)    # brings the whole liver back
        else:
            self._request_render()

    def _remove_actor(self, name: str) -> None:
        try:
            self.plotter.remove_actor(name, render=False)
        except Exception:
            pass

    def _remove_plane_widget(self) -> None:
        if self._plane_widget is not None:
            try:
                self.plotter.clear_plane_widgets()
            except Exception as err:
                print(f"[3D] Could not remove plane widget: {err}")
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
            self._remove_actor(name)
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

        self._remove_actor("cut_plane")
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
 
    def _set_status(self, text: str) -> None:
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
            traceback.print_exc()
            self._set_status(f"3D rendering failed: {type(err).__name__}: {err}")
 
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
            b for b in (mask_bounds_mm(m.voxel_data, m.spacing_xyz, m.origin, m.direction)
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
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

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
