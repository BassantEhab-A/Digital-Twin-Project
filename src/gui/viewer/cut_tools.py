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
from pyvista.plotting.render_window_interactor import InteractorStyleCaptureMixin
from vtkmodules.vtkCommonCore import vtkCommand
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleSwitch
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
        # `iren` is pyvista's interactor wrapper, not the VTK object the widget
        # asks for; the raw vtkRenderWindowInteractor hangs off `.interactor`.
        widget.SetInteractor(self._plotter.iren.interactor)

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

    def move(self, point, normal) -> None:
        """Sit the representation on another plane, without firing drag signals.

        The sliders describe the same plane the widget shows, and a slider move
        reaches here through the panel's cut change. Setting the representation
        directly updates its drawing on the next render and raises no
        InteractionEvent, so the mouse is not reported as having dragged.
        """
        self._representation.SetOrigin(*(_as3(point)))
        self._representation.SetNormal(*(_as3(normal)))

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
        self._release_on_style = False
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
        self._release_tag, self._release_on_style = self._register_release()

    def stop(self) -> None:
        if not self.active:
            return
        if self._release_on_style:
            self._plotter.iren.style.RemoveObserver(self._release_tag)
        else:
            self._plotter.iren.remove_observer(self._release_tag)
        self._plotter.disable_picking()
        self._release_tag = self._candidate = None
        self._release_on_style = False

    def _register_release(self) -> tuple:
        """Register the release observer where pyvista answers for its tag.

        pyvista's capture interactor styles - the trackball camera is the
        default - swallow release events at the interactor, so add_observer
        quietly routes them onto the style and returns None: the callback runs
        but no tag survives, leaving a tool that starts and can never stop.
        On those styles the observer goes on the style itself, where the tag
        comes back and `stop` can take it off again.
        """
        style = self._plotter.iren.style
        if isinstance(style, InteractorStyleCaptureMixin):
            return style.AddObserver('LeftButtonReleaseEvent', self._on_release), True
        return self._plotter.iren.add_observer(
            'LeftButtonReleaseEvent', self._on_release), False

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

def _event_position(plotter) -> tuple:
    """Where the mouse was for the event VTK is dispatching right now.

    pyvista's interactor wrapper answers `get_event_position()` and not the VTK
    name, so this is the one place that knows which of the two to ask.
    """
    return tuple(int(v) for v in plotter.iren.get_event_position())


def _as3(point) -> tuple:
    return tuple(float(v) for v in np.asarray(point, dtype=float).ravel()[:3])
