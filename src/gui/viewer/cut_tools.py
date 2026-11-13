"""The two things the user can grab in the 3D view: a plane, and a trace.

Both classes are adapters between a VTK event loop and patient millimetres. A
widget hands back an origin and a normal, a picker hands back the point under
the cursor, and the resection module decides what either means. Nothing here
can be wrong in a way that quietly changes a plan.

That is also why this module has no test file: it needs a realised render
window, which does not exist offscreen. Every decision that can be made
without one lives in `resection_module/freehand.py` and in `cut_surface.py`,
both of which are tested.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal
from vtkmodules.vtkCommonCore import vtkCommand
from vtkmodules.vtkInteractionStyle import (
    vtkInteractorStyleSwitch,
    vtkInteractorStyleUser,
)
from vtkmodules.vtkInteractionWidgets import (
    vtkImplicitPlaneRepresentation,
    vtkImplicitPlaneWidget2,
)
from vtkmodules.vtkRenderingCore import vtkCellPicker

# The widget's handles sit just outside the organ: inside it, they are lost
# among the surfaces the user is trying to cut.
PLACE_FACTOR = 1.02
# Press and release further apart than this is the user orbiting, not clicking.
CLICK_TOLERANCE_PX = 4.0
# How close to the ray a surface has to be for a picked point to count, as a
# fraction of the scene diagonal - VTK's own tolerance units.
PICK_TOLERANCE = 0.005


class PlaneDragTool(QObject):
    """A cutting plane the user moves and rotates with the mouse.

    `vtkImplicitPlaneWidget2` is VTK's own tool for this, and its state is an
    origin and a normal in world coordinates - which in this scene are patient
    millimetres - so what it reports is already a `CuttingPlane`.
    """

    dragged = Signal(object)     # (point, normal) at every step of the drag
    released = Signal(object)    # (point, normal) once, when the mouse comes up

    def __init__(self, plotter, parent=None):
        super().__init__(parent)
        self._plotter = plotter
        self._widget = None
        self._representation = None
        self._observer_tags = ()
        self._camera_style = None

    @property
    def active(self) -> bool:
        return self._widget is not None

    def start(self, bounds, point, normal) -> None:
        """Place the widget on the current cut and hand it the mouse.

        `bounds` is the scene box the widget is placed in, so the plane arrives
        the size of the liver instead of filling the window.
        """
        if self.active:
            return
        representation = vtkImplicitPlaneRepresentation()
        representation.SetPlaceFactor(PLACE_FACTOR)
        representation.PlaceWidget(tuple(float(v) for v in bounds))
        representation.SetOrigin(*(_as3(point)))
        representation.SetNormal(*(_as3(normal)))

        widget = vtkImplicitPlaneWidget2()
        widget.SetRepresentation(representation)
        widget.SetInteractor(self._plotter.iren)

        # The plain trackball style answers the left button before any widget
        # gets it. vtkInteractorStyleSwitch is the style VTK's own widget tests
        # run under: it keeps orbiting the camera and lets a widget under the
        # cursor keep the event instead.
        self._camera_style = self._plotter.iren.style
        switch = vtkInteractorStyleSwitch()
        switch.SetCurrentStyleToTrackballCamera()
        self._plotter.iren.style = switch

        self._observer_tags = (
            representation.AddObserver(vtkCommand.InteractionEvent, self._on_drag),
            representation.AddObserver(vtkCommand.EndInteractionEvent, self._on_release),
        )
        # VTK only holds the widget by pointer, so both halves have to outlive
        # this method on `self` or the Python wrappers free them mid-drag.
        self._widget, self._representation = widget, representation
        widget.EnabledOn()

    def stop(self) -> None:
        """Give the mouse back to the camera and drop the widget."""
        if self._widget is None:
            return
        self._widget.EnabledOff()
        for tag in self._observer_tags:
            self._representation.RemoveObserver(tag)
        self._observer_tags = ()
        if self._camera_style is not None:
            self._plotter.iren.style = self._camera_style
        self._widget = self._representation = self._camera_style = None

    def plane(self) -> tuple:
        """(point, normal) where the widget sits now, in patient millimetres."""
        return (np.asarray(self._representation.GetOrigin(), dtype=float),
                np.asarray(self._representation.GetNormal(), dtype=float))

    def _on_drag(self, _caller, _event) -> None:
        self.dragged.emit(self.plane())

    def _on_release(self, _caller, _event) -> None:
        self.released.emit(self.plane())


class ScissorsTool(QObject):
    """Clicks on the liver surface, one signal per click.

    pyvista picks when the button goes down, but going down is also how the
    user starts an orbit - so the hit is held as a candidate until the release
    says whether the mouse moved. Without that, rotating the view would fill
    the trace with points the user never meant to place.
    """

    clicked = Signal(object)     # one point, patient mm, on a visible surface

    def __init__(self, plotter, parent=None):
        super().__init__(parent)
        self._plotter = plotter
        self._release_tag = None
        self._candidate = None
        self._pressed_at = (0, 0)

    @property
    def active(self) -> bool:
        return self._release_tag is not None

    def start(self) -> None:
        if self.active:
            return
        # 'cell' picks the rendered surface, not the nearest voxel centre, and
        # pyvista reports nothing at all when the cursor is off a mesh - so
        # clicks on empty space never reach the trace.
        self._plotter.enable_point_picking(
            callback=self._on_pick, picker='cell', left_clicking=True,
            show_point=False, show_message=False)
        self._release_tag = self._plotter.iren.add_observer(
            'LeftButtonReleaseEvent', self._on_release)

    def stop(self) -> None:
        if not self.active:
            return
        self._plotter.iren.remove_observer(self._release_tag)
        self._plotter.disable_picking()
        self._release_tag = self._candidate = None

    def _on_pick(self, point) -> None:
        self._candidate = np.asarray(point, dtype=float)
        self._pressed_at = _event_position(self._plotter)

    def _on_release(self, _interactor, _event) -> None:
        clicked, self._candidate = self._candidate, None
        if clicked is not None and not self._moved_since_press():
            self.clicked.emit(clicked)

    def _moved_since_press(self) -> bool:
        x, y = _event_position(self._plotter)
        px, py = self._pressed_at
        return float((x - px) ** 2 + (y - py) ** 2) > CLICK_TOLERANCE_PX ** 2


class FreehandStrokeTool(QObject):
    """A line drawn with the left button held down, picked off the surface.

    A stroke is a gesture, so the tool that captures it has to own the mouse:
    `vtkInteractorStyleUser` leaves the camera alone, which is how the left
    button becomes "draw" instead of "orbit" - the conflict the design warns
    about. Every other event is handed to the style that was here before, so
    panning, dollying and zooming keep working while the button is down.

    Every point is a hit on a visible surface, in patient millimetres; nothing
    here decides what the line means. `resection_module.freehand` does that, and
    filtering and fitting are its job, so a drag that leaves the liver mid-way
    simply contributes fewer points.
    """

    progressed = Signal(object)     # the stroke so far, as the drag passes over tissue
    finished = Signal(object)       # the whole stroke, in the order it was drawn
    cancelled = Signal()            # a drag cut short, e.g. because the case changed

    # The camera keeps these; only the left button belongs to the stroke.
    # Moving the mouse is answered by `_on_move`, which forwards it when it is
    # not drawing: a second observer would let the camera orbit underneath a
    # line that is still being drawn.
    FORWARDS = {
        "RightButtonPressEvent": "OnRightButtonDown",
        "RightButtonReleaseEvent": "OnRightButtonUp",
        "MiddleButtonPressEvent": "OnMiddleButtonDown",
        "MiddleButtonReleaseEvent": "OnMiddleButtonUp",
        "MouseWheelForwardEvent": "OnMouseWheelForward",
        "MouseWheelBackwardEvent": "OnMouseWheelBackward",
    }
    MOVE_HANDLER = "OnMouseMove"

    def __init__(self, plotter, parent=None):
        super().__init__(parent)
        self._plotter = plotter
        self._style = None
        self._previous_style = None
        self._observer_tags = ()
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(PICK_TOLERANCE)
        self._points: tuple = ()
        self._drawing = False
        self._pick_list = lambda: ()

    @property
    def active(self) -> bool:
        return self._style is not None

    def start(self, pick_list) -> None:
        """Take the mouse; `pick_list()` says which surfaces may be drawn on."""
        if self.active:
            return
        self._pick_list = pick_list
        self._previous_style = self._plotter.iren.style
        # VTK holds the style by pointer, so the Python object has to stay here.
        self._style = vtkInteractorStyleUser()
        self._plotter.iren.style = self._style
        # The style we replaced stops being the one VTK dispatches to, so it has
        # to be re-attached before its own handlers can answer anything.
        self._previous_style.SetInteractor(self._plotter.iren.interactor)

        interactor = self._plotter.iren
        self._observer_tags = (
            interactor.add_observer("LeftButtonPressEvent", self._on_press),
            interactor.add_observer("MouseMoveEvent", self._on_move),
            interactor.add_observer("LeftButtonReleaseEvent", self._on_release),
            *(interactor.add_observer(event, self._forward_to(handler))
              for event, handler in self.FORWARDS.items()))

    def stop(self) -> None:
        """Give the mouse back to the camera, and drop an unfinished line."""
        if not self.active:
            return
        for tag in self._observer_tags:
            self._plotter.iren.remove_observer(tag)
        self._observer_tags = ()
        self._plotter.iren.style = self._previous_style
        self._style, self._previous_style = None, None
        drawing, self._drawing = self._drawing, False
        self._points = ()
        if drawing:
            self.cancelled.emit()

    # ------------------------------------------------------------- the gesture
    def _on_press(self, _interactor, _event) -> None:
        self._points = ()
        self._drawing = True
        self._add_hit()

    def _on_move(self, interactor, event) -> None:
        if self._drawing:
            self._add_hit()
            self._plotter.render()
            return
        self._forward_to(self.MOVE_HANDLER)(interactor, event)

    def _on_release(self, _interactor, _event) -> None:
        """Hand over the whole stroke; a drag that missed the tissue says so."""
        if not self._drawing:
            return
        self._drawing = False
        self.finished.emit(self._points)
        self._points = ()

    def _add_hit(self) -> None:
        """Extend the stroke by the tissue under the cursor, if there is any."""
        point = self._pick()
        if point is None:
            return
        self._points += (point,)
        self.progressed.emit(self._points)

    def _pick(self):
        """The tissue under the cursor, in patient millimetres, or None.

        The picker is told which actors may answer, in VTK's own pick list: the
        bounding box, the orientation labels and the line being drawn are all in
        the scene too, and a point picked off one of them is not on the liver.
        """
        self._picker.InitializePickList()
        for actor in self._pick_list():
            self._picker.AddPickList(actor)
        self._picker.PickFromListOn()

        x, y = _event_position(self._plotter)
        if not self._picker.Pick(x, y, 0, self._plotter.renderer):
            return None
        return tuple(float(v) for v in self._picker.GetPickPosition())

    def _forward_to(self, handler_name: str):
        """Let the style that was here before answer the event as it always did."""
        def forward(interactor, _event):
            handler = getattr(self._previous_style, handler_name, None)
            if handler is not None:
                handler()
        return forward


def _event_position(plotter) -> tuple:
    """Where the mouse was for the event VTK is dispatching right now.

    pyvista's interactor wrapper answers `get_event_position()` and not the VTK
    name, so this is the one place that knows which of the two to ask.
    """
    return tuple(int(v) for v in plotter.iren.get_event_position())


def _as3(point) -> tuple:
    return tuple(float(v) for v in np.asarray(point, dtype=float).ravel()[:3])
