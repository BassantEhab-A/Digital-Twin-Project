"""Mouse tools of the 3D view: draw a freehand contour, or brush on the liver.

While a tool is on, the left button belongs to it; right / middle button (and, for
drawing, the wheel) still move the camera. A tool only reports what the mouse did
(points on the surface and viewing directions); the cut itself is made elsewhere.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk

from src.resection_module.brush import DEPTH_LIMITS_MM, RADIUS_LIMITS_MM
from src.resection_module.freehand import display_ray

LINE_LIFT_MM = 0.4             # draw lines slightly toward the camera (no z-fighting)
STROKE_COLOR = "#facc15"
STROKE_MIN_STEP_MM = 0.5
BRUSH_COLORS = {"cut": "#ef4444", "restore": "#22c55e"}
WHEEL_FACTOR = 1.1


class _MouseTool:
    """Takes mouse events before the camera does, and gives them back on stop()."""

    status = ""                # shown above the 3D view while the tool is on
    actors = ()                # names of the actors the tool draws

    def __init__(self, viewer):
        self.viewer = viewer
        self.plotter = viewer.plotter
        self._observers = []

    @property
    def active(self) -> bool:
        return bool(self._observers)

    def _listen(self, handlers: dict) -> None:
        iren = self.plotter.iren.interactor
        self._observers = [iren.AddObserver(event, handler, 10.0)    # before the camera style
                           for event, handler in handlers.items()]
        self.viewer.set_status(self.status)

    def stop(self) -> None:
        if not self.active:
            return
        iren = self.plotter.iren.interactor
        for tag in self._observers:
            iren.RemoveObserver(tag)
        self._observers = []
        for name in self.actors:
            self.viewer.remove_actor(name)
        if self.viewer.status.text() == self.status:
            self.viewer.set_status("")
        self.plotter.render()

    def _consume(self, obj) -> None:
        """Stop the event here, so the camera does not move."""
        for tag in self._observers:
            command = obj.GetCommand(tag)
            if command is not None:
                command.SetAbortFlag(1)

    def _mouse(self):
        return self.plotter.iren.interactor.GetEventPosition()


class FreehandTool(_MouseTool):
    """Left-drag draws on the surface.

    Every mouse position is turned into a camera ray and cast onto the surface
    (caster.cast). On release, on_finished(points, view_direction) is called with
    the hit points of the stroke.
    """
    status = ("Draw: hold the LEFT button and trace a closed loop on the liver. "
              "Right/middle button and wheel still move the camera.")
    actors = ("freehand_stroke",)

    def start(self, caster, on_finished) -> None:
        self.stop()
        self.caster, self.on_finished = caster, on_finished
        self.stroke = None                           # hit points while the button is down
        self.direction = None
        self._listen({"LeftButtonPressEvent": self._press, "MouseMoveEvent": self._move,
                      "LeftButtonReleaseEvent": self._release})

    def _hit(self):
        return self.caster.cast(*display_ray(self.plotter.renderer, *self._mouse()))

    def _press(self, obj, _event):
        self._consume(obj)
        self.stroke = []
        self.direction = tuple(self.plotter.camera.GetDirectionOfProjection())
        self.viewer.remove_actor("freehand_stroke")
        self._add(self._hit())

    def _move(self, obj, _event):
        if self.stroke is None:
            return                                   # not drawing: normal hover
        self._consume(obj)
        self._add(self._hit())

    def _release(self, obj, _event):
        if self.stroke is None:
            return
        self._consume(obj)
        stroke, self.stroke = self.stroke, None
        self.viewer.remove_actor("freehand_stroke")
        self.on_finished(np.asarray(stroke, float).reshape(-1, 3), self.direction)

    def _add(self, hit):
        if hit is None:
            return                                   # ray missed the liver
        if self.stroke and np.linalg.norm(hit - self.stroke[-1]) < STROKE_MIN_STEP_MM:
            return
        self.stroke.append(hit)
        if len(self.stroke) >= 2:
            points = np.asarray(self.stroke) - LINE_LIFT_MM * np.asarray(self.direction)
            self.plotter.add_mesh(
                pv.lines_from_points(points), color=STROKE_COLOR, line_width=4,
                render_lines_as_tubes=True, name="freehand_stroke", lighting=False,
                reset_camera=False, render=False, pickable=False)
        self.plotter.render()


class BrushTool(_MouseTool):
    """3D brush: left-drag cuts / restores, wheel = radius, Ctrl+wheel = depth.

    Picking uses vtkCellPicker on the displayed remnant (and, in restore mode, the
    removed part). on_stroke(points, directions) is called on release with the
    picked points and the viewing ray of each; on_radius / on_depth when the wheel
    changed the size.
    """
    status = ("Brush: LEFT-drag cuts · wheel = radius · Ctrl+wheel = depth · "
              "Ctrl+Z = undo · right/middle button moves the camera")
    actors = ("brush_cursor", "brush_depth", "brush_trail")

    def start(self, radius, depth, mode, on_stroke, on_radius=None, on_depth=None) -> None:
        self.stop()
        self.radius, self.depth, self.mode = float(radius), float(depth), mode
        self.on_stroke, self.on_radius, self.on_depth = on_stroke, on_radius, on_depth
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        self.picker.PickFromListOn()
        self._locators = {}
        self._line = None                            # shows the depth under the cursor
        self._pressing = False
        self._points, self._directions = [], []
        self._last_hit = None
        self._listen({"LeftButtonPressEvent": self._press, "MouseMoveEvent": self._move,
                      "LeftButtonReleaseEvent": self._release,
                      "MouseWheelForwardEvent": self._wheel,
                      "MouseWheelBackwardEvent": self._wheel, "LeaveEvent": self._leave})

    def set(self, radius=None, depth=None, mode=None) -> None:
        if not self.active:
            return
        if radius is not None:
            self.radius = float(np.clip(radius, *RADIUS_LIMITS_MM))
        if depth is not None:
            self.depth = float(np.clip(depth, *DEPTH_LIMITS_MM))
        if mode is not None:
            self.mode = mode
        self._draw_cursor(self._last_hit)
        self.plotter.render()

    # ---- picking
    def _targets(self) -> list:
        names = ["resection_retained"]
        if self.mode == "restore":
            names.append("resection_removed")        # paint back onto the removed part
        return [self.plotter.actors[n] for n in names if n in self.plotter.actors]

    def pick(self, x, y):
        """vtkCellPicker at display (x, y) -> (point, ray direction) or None."""
        picker = self.picker
        picker.InitializePickList()
        datasets = {}
        for actor in self._targets():
            picker.AddPickList(actor)
            dataset = actor.GetMapper().GetInput()
            datasets[id(dataset)] = dataset
        # one cell locator per displayed mesh (rebuilt only when the mesh changes)
        if set(self._locators) != set(datasets):
            picker.RemoveAllLocators()
            self._locators = {}
            for key, dataset in datasets.items():
                locator = vtk.vtkStaticCellLocator()
                locator.SetDataSet(dataset)
                locator.BuildLocator()
                picker.AddLocator(locator)
                self._locators[key] = locator
        if not datasets or not picker.Pick(float(x), float(y), 0.0, self.plotter.renderer):
            return None
        if picker.GetCellId() < 0:
            return None
        point = np.asarray(picker.GetPickPosition(), float)
        camera = self.plotter.camera
        if camera.GetParallelProjection():
            direction = np.asarray(camera.GetDirectionOfProjection(), float)
        else:
            direction = point - np.asarray(camera.GetPosition(), float)
        return point, direction / np.linalg.norm(direction)

    # ---- drawing
    def _draw_cursor(self, hit) -> None:
        color = BRUSH_COLORS[self.mode]
        cursor = self.plotter.actors.get("brush_cursor")
        if cursor is None:
            cursor = self.plotter.add_mesh(
                pv.Sphere(radius=1.0, theta_resolution=24, phi_resolution=16),
                color=color, opacity=0.35, name="brush_cursor",
                pickable=False, reset_camera=False, render=False, lighting=True)
            self._line = pv.Line((0, 0, 0), (0, 0, 1))
            self.plotter.add_mesh(self._line, color=color, line_width=3,
                                  name="brush_depth", pickable=False, reset_camera=False,
                                  render=False, lighting=False)
        for actor in (cursor, self.plotter.actors.get("brush_depth")):
            if actor is not None:
                actor.GetProperty().SetColor(pv.Color(color).float_rgb)
                actor.SetVisibility(hit is not None)
        if hit is None:
            return
        point, direction = hit
        cursor.SetPosition(*point)
        cursor.SetScale(self.radius)
        self._line.points = np.array([point, point + self.depth * direction])
        self._line.Modified()

    def _add_sample(self, hit) -> None:
        point, direction = hit
        if self._points and np.linalg.norm(point - self._points[-1]) < 0.25 * self.radius:
            return
        self._points.append(point)
        self._directions.append(direction)
        trail = pv.PolyData(np.asarray(self._points)).glyph(
            geom=pv.Sphere(radius=self.radius, theta_resolution=12, phi_resolution=8),
            scale=False, orient=False)
        self.viewer.remove_actor("brush_trail")
        self.plotter.add_mesh(trail, color=BRUSH_COLORS[self.mode], opacity=0.25,
                              name="brush_trail", pickable=False, reset_camera=False,
                              render=False)

    def _follow(self, hit) -> None:
        self._last_hit = hit
        if self._pressing and hit is not None:
            self._add_sample(hit)
        self._draw_cursor(hit)
        self.plotter.render()

    # ---- events
    def _press(self, obj, _event):
        self._consume(obj)
        self._pressing, self._points, self._directions = True, [], []
        self.viewer.remove_actor("brush_trail")
        self._follow(self.pick(*self._mouse()))

    def _move(self, obj, _event):
        if self._pressing:
            self._consume(obj)
        self._follow(self.pick(*self._mouse()))

    def _release(self, obj, _event):
        if not self._pressing:
            return
        self._consume(obj)
        self._pressing = False
        points, directions = self._points, self._directions
        self._points, self._directions = [], []
        if points:
            self.on_stroke(np.asarray(points), np.asarray(directions))
        if self.active:                              # the callback may have stopped the brush
            self.viewer.remove_actor("brush_trail")
            self._draw_cursor(self.pick(*self._mouse()))
            self.plotter.render()

    def _wheel(self, obj, event):
        self._consume(obj)
        factor = WHEEL_FACTOR if event == "MouseWheelForwardEvent" else 1.0 / WHEEL_FACTOR
        # values are rounded to 0.1 mm so the cursor, the spin boxes and the
        # stroke all use exactly the same size
        if obj.GetControlKey():
            step = max(abs(self.depth * (factor - 1.0)), 1.0)
            self.set(depth=round(self.depth + (step if factor > 1 else -step), 1))
            if self.on_depth:
                self.on_depth(self.depth)
        else:
            self.set(radius=round(self.radius * factor, 1))
            if self.on_radius:
                self.on_radius(self.radius)

    def _leave(self, _obj, _event):
        self._last_hit = None
        self._draw_cursor(None)
        self.plotter.render()
