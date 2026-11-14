"""
Resection tab: place a cutting surface, preview it, then confirm or cancel.

UI only - the cutting maths lives in src/resection_module and MainWindow owns
the worker thread.

Two kinds of update leave this widget:
  * `cut_changed` fires while a control moves. Drawing the cut surface is
    cheap, so the 3D viewer can follow the finger.
  * `preview_requested` fires only on the button. Turning the surface into two
    liver masks is not cheap, so it never runs unasked.

A preview also fills the resectogram pane with the cut face seen flat, and
`export_requested` asks MainWindow to write the plan and its measurements to
the case's results directory.

Four surfaces can be placed (plan Stage 5): the flat plane, a wedge of two
planes, an island cut out by a closed spline and a plane deformed by a curved
patch. The base controls - orientation, tilt, position - describe a plane and
each method reads it as its own starting surface, so the same rig places all
four.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.core.stuctures import STRUCTURE_BY_KEY
from src.gui.viewer.resectogram_view import ResectogramView
from src.gui.viewer.viewer_3d import (
    MARGIN_COLOR,
    RESECTED_COLOR,
    REMAINING_COLOR,
)
from src.resection_module.cutting_plane import AXIS_NORMALS, CuttingPlane, in_plane_axes
from src.resection_module.freehand import cut_from_stroke, cut_from_trace
from src.resection_module.resection_geometry import (
    DEFAULT_SWEEP_MM,
    BezierCut,
    MultiPlaneCut,
    SplineCut,
)

# Which way the position/tilt sliders push the plane.
TILT_AXES = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
}
# The four surfaces of plan Stage 5, in the order the combo offers them.
METHOD_LABELS = {
    "plane": "Flat plane",
    "multi_plane": "Two planes (wedge)",
    "spline": "Spline island",
    "bezier": "Curved surface",
}
# The checkboxes wear the same colours the 3D pane draws them in.
REGION_LABELS = {
    "resected": "Specimen (resected)",
    "remaining": "Remnant (future liver)",
    "margin": "At-risk margin band",
    "liver": "Original liver (context)",
}
REGION_COLORS = {
    "resected": RESECTED_COLOR,
    "remaining": REMAINING_COLOR,
    "margin": MARGIN_COLOR,
    "liver": STRUCTURE_BY_KEY["liver"].color,
}
HINT_NO_CASE = "Load a CT and segment the liver to plan a resection."
HINT_NO_OPERATIONS = "Nothing confirmed yet: the plan is the whole liver."


class _LabeledSlider(QWidget):
    """A slider that says what its value means."""

    value_changed = Signal(int)

    def __init__(self, text: str, suffix: str = "", parent=None):
        super().__init__(parent)
        self._text = text
        self._suffix = suffix

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.label = QLabel()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._on_changed)
        layout.addWidget(self.label)
        layout.addWidget(self.slider)
        self._refresh()

    @property
    def value(self) -> int:
        return self.slider.value()

    def set_range(self, low: int, high: int, value: int) -> None:
        """Move without emitting `value_changed` (a range reset is not an edit)."""
        self.slider.blockSignals(True)
        self.slider.setRange(int(low), int(high))
        self.slider.setValue(int(np.clip(value, low, high)))
        self.slider.blockSignals(False)
        self._refresh()

    def _on_changed(self, _value: int) -> None:
        self._refresh()
        self.value_changed.emit(self.value)

    def _refresh(self) -> None:
        self.label.setText(f"{self._text}: {self.value}{self._suffix}")


class ResectionTab(QWidget):
    """Controls for planning a virtual liver resection."""

    cut_changed = Signal(object)              # a Cut
    preview_requested = Signal()
    confirm_requested = Signal()
    cancel_requested = Signal()
    centre_requested = Signal()
    export_requested = Signal()
    undo_requested = Signal()                 # the last accepted operation
    redo_requested = Signal()
    reset_requested = Signal()                # the whole plan, back to the liver
    region_visibility_changed = Signal(str, bool)

    def __init__(self):
        super().__init__()
        self._engine = None
        self._centre = None                    # plane pivot, patient mm
        self._placed_cut = None                # a whole cut taken from the mouse
        self._placed_plane = None              # a plane taken from the mouse
        self._preview = None                   # last computed ResectionResult
        self._plan = None                      # what the accepted operations make
        self._confirmed = False
        self._processing = False
        self._build_ui()
        self.set_case(None)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        self.hint_label = QLabel(HINT_NO_CASE)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color:#666; font-size:11px;")
        layout.addWidget(self.hint_label)

        # ---- the cutting surface ------------------------------------
        self.cut_group = QGroupBox("Cutting surface")
        cut_layout = QVBoxLayout(self.cut_group)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(QLabel("Method"))
        self.method_combo = QComboBox()
        for key, label in METHOD_LABELS.items():
            self.method_combo.addItem(label, key)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        row_layout.addWidget(self.method_combo, 1)
        cut_layout.addWidget(row)

        row2 = QWidget()
        row2_layout = QHBoxLayout(row2)
        row2_layout.setContentsMargins(0, 0, 0, 0)
        row2_layout.addWidget(QLabel("Orientation"))
        self.axis_combo = QComboBox()
        for axis in AXIS_NORMALS:
            self.axis_combo.addItem(axis.capitalize(), axis)
        row2_layout.addWidget(self.axis_combo, 1)
        self.centre_button = QPushButton("Centre on crosshair")
        self.centre_button.clicked.connect(self.centre_requested)
        row2_layout.addWidget(self.centre_button)
        self.axis_combo.currentIndexChanged.connect(self._on_control_moved)
        cut_layout.addWidget(row2)

        self.position_slider = _LabeledSlider("Position along normal", " mm")
        self.position_slider.value_changed.connect(self._on_control_moved)
        cut_layout.addWidget(self.position_slider)

        self.tilt_sliders = {}
        for name, _axis in TILT_AXES.items():
            slider = _LabeledSlider(f"Tilt about {name}", " deg")
            slider.set_range(-90, 90, 0)
            slider.value_changed.connect(self._on_control_moved)
            self.tilt_sliders[name] = slider
            cut_layout.addWidget(slider)

        # What each method adds to the plane the controls above describe.
        self.method_sliders = {
            "multi_plane": _LabeledSlider("Second plane hinged by", " deg"),
            "spline": _LabeledSlider("Island radius", " mm"),
            "bezier": _LabeledSlider("Surface bulge", " mm"),
        }
        self.depth_slider = _LabeledSlider("Island depth", " mm")
        self.method_sliders["multi_plane"].set_range(5, 80, 30)
        self.method_sliders["spline"].set_range(2, 60, 15)
        self.method_sliders["bezier"].set_range(-30, 30, 10)
        self.depth_slider.set_range(2, int(DEFAULT_SWEEP_MM), 20)
        for slider in (*self.method_sliders.values(), self.depth_slider):
            slider.value_changed.connect(self._on_parameter_moved)
            cut_layout.addWidget(slider)

        self.method_parameters = {
            "plane": (),
            "multi_plane": (self.method_sliders["multi_plane"],),
            "spline": (self.method_sliders["spline"], self.depth_slider),
            "bezier": (self.method_sliders["bezier"],),
        }

        margin_row = QWidget()
        margin_layout = QHBoxLayout(margin_row)
        margin_layout.setContentsMargins(0, 0, 0, 0)
        margin_layout.addWidget(QLabel("Safety margin"))
        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.0, 20.0)
        self.margin_spin.setSingleStep(0.5)
        self.margin_spin.setDecimals(1)
        self.margin_spin.setSuffix(" mm")
        self.margin_spin.valueChanged.connect(self._on_margin_changed)
        margin_layout.addWidget(self.margin_spin, 1)
        cut_layout.addWidget(margin_row)
        self._show_method_parameters()

        self.preview_button = QPushButton("Preview resection")
        self.preview_button.clicked.connect(self.preview_requested)
        self.confirm_button = QPushButton("Confirm plan")
        self.confirm_button.clicked.connect(self.confirm_requested)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel_requested)
        buttons = QHBoxLayout()
        buttons.addWidget(self.preview_button)
        buttons.addWidget(self.confirm_button)
        buttons.addWidget(self.cancel_button)
        cut_layout.addLayout(buttons)

        # A line drawn on the surface says where to cut, not which half comes
        # away: the plane starts on the smaller side, and this is the last word.
        self.flip_button = QPushButton("Take the other side")
        self.flip_button.setToolTip("Swap which half of the liver the surface removes")
        self.flip_button.clicked.connect(self.flip_side)
        cut_layout.addWidget(self.flip_button)

        layout.addWidget(self.cut_group)

        # ---- the operations accepted so far ---------------------------
        history_group = QGroupBox("Accepted operations")
        history_layout = QHBoxLayout(history_group)
        self.operations_label = QLabel(HINT_NO_OPERATIONS)
        self.operations_label.setWordWrap(True)
        self.operations_label.setStyleSheet("color:#666; font-size:11px;")
        self.undo_button = QPushButton("Undo last")
        self.undo_button.clicked.connect(self.undo_requested)
        self.redo_button = QPushButton("Redo")
        self.redo_button.clicked.connect(self.redo_requested)
        self.reset_button = QPushButton("Reset plan")
        self.reset_button.setToolTip("Take every accepted operation out of the plan; "
                                     "Cancel only discards the preview")
        self.reset_button.clicked.connect(self.reset_requested)
        history_layout.addWidget(self.operations_label, 1)
        history_layout.addWidget(self.undo_button)
        history_layout.addWidget(self.redo_button)
        history_layout.addWidget(self.reset_button)
        layout.addWidget(history_group)

        # ---- what is displayed --------------------------------------
        display_group = QGroupBox("Display")
        display_layout = QVBoxLayout(display_group)
        self.region_checks = {}
        for region, label in REGION_LABELS.items():
            check = QCheckBox(label)
            check.setChecked(region != "liver")
            check.setStyleSheet(f"color:{REGION_COLORS[region]};")
            check.toggled.connect(
                lambda checked, r=region: self.region_visibility_changed.emit(r, checked)
            )
            self.region_checks[region] = check
            display_layout.addWidget(check)
        layout.addWidget(display_group)

        # ---- the cut face, flat --------------------------------------
        self.resectogram_group = QGroupBox("Resectogram")
        resectogram_layout = QVBoxLayout(self.resectogram_group)
        self.resectogram_view = ResectogramView()
        resectogram_layout.addWidget(self.resectogram_view)
        layout.addWidget(self.resectogram_group)

        # ---- outcome -------------------------------------------------
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextFormat(Qt.RichText)
        self.summary_label.setStyleSheet("font-size:11px;")
        layout.addWidget(self.summary_label)

        self.export_button = QPushButton("Export plan and measurements")
        self.export_button.clicked.connect(self.export_requested)
        layout.addWidget(self.export_button)

        layout.addStretch()

    # ------------------------------------------------------------- case API
    def set_case(self, engine) -> None:
        """Bind the tab to a resection engine (None: no plan can be made)."""
        self._engine = engine
        self._preview = None
        self._plan = None
        self._confirmed = False
        self._centre = None
        self._placed_cut = None        # they belonged to the previous liver
        self._placed_plane = None
        self.set_processing(False)
        if engine is None:
            self.cut_group.setEnabled(False)
            self.hint_label.setText(HINT_NO_CASE)
            self.hint_label.setVisible(True)
            self.summary_label.setText("")
            self.resectogram_view.set_resectogram(None)
            self.operations_label.setText(HINT_NO_OPERATIONS)
            self._refresh_buttons()
            return

        try:
            self._centre = tuple(float(v) for v in engine.liver_centre_mm)
            reach = int(np.ceil(engine.plane_offset_limit_mm()))
        except Exception as error:
            self.set_case(None)
            self.hint_label.setText(f"Resection unavailable: {error}")
            return

        self.cut_group.setEnabled(True)
        self.hint_label.setVisible(False)
        self.position_slider.set_range(-reach, reach, 0)
        for slider in self.tilt_sliders.values():
            slider.set_range(-90, 90, 0)
        self.axis_combo.setCurrentIndex(0)
        self._refresh_buttons()
        self._emit_cut()

    def set_processing(self, processing: bool) -> None:
        self._processing = bool(processing)
        self.cut_group.setEnabled(self._engine is not None and not self._processing)
        self._refresh_buttons()

    def set_error(self, message: str) -> None:
        self.summary_label.setText(f"<span style='color:#b3312c'>{message}</span>")

    def show_preview(self, result) -> None:
        """Display what a computed cut does; the user still has to confirm it."""
        self._preview = result
        self.set_processing(False)
        self.resectogram_view.set_resectogram(result.resectogram)
        self.summary_label.setText(self._describe(result))
        self._refresh_buttons()

    def set_confirmed(self, confirmed: bool) -> None:
        self._confirmed = bool(confirmed)
        if self._preview is not None:
            self.summary_label.setText(self._describe(self._preview))
        self._refresh_buttons()

    def show_plan(self, result) -> None:
        """Display the accepted operations as one plan; None when the plan is empty.

        Confirming, undoing and redoing all change the plan rather than the
        surface being previewed, so this rewrites the summary and the operation
        list and leaves the resectogram the preview filled.
        """
        self._plan = result
        self.operations_label.setText(self._describe_operations())
        if result is not None:
            self.summary_label.setText(self._describe(result))
        self._refresh_buttons()

    def reset_plan(self):
        """Forget the preview and the confirmation; the sliders keep the plane."""
        self._preview = None
        self._plan = None
        self._confirmed = False
        self.resectogram_view.set_resectogram(None)
        self.summary_label.setText("")
        self.operations_label.setText(self._describe_operations())
        self._refresh_buttons()

    # ----------------------------------------------------------- plane state
    @property
    def current_axis(self) -> str:
        return self.axis_combo.currentData()

    @property
    def current_method(self) -> str:
        return self.method_combo.currentData()

    @property
    def centre_mm(self):
        """The point the plane pivots on, in patient millimetres."""
        return self._centre

    def current_plane(self):
        """The plane the orientation controls describe, or None without a case.

        Every method starts here: the wedge adds a second plane to it, the
        island lies in it and the curved surface is it, deformed.
        """
        if self._engine is None or self._centre is None:
            return None
        plane = CuttingPlane(point=self._centre, normal=AXIS_NORMALS[self.current_axis])
        for name, slider in self.tilt_sliders.items():
            if slider.value:
                plane = plane.rotated(TILT_AXES[name], slider.value)
        return plane.translated(self.position_slider.value)

    def base_plane(self):
        """The plane the selected method stands on: the dragged one, else the controls'.

        A surface grabbed in the 3D view cannot be written back into three tilt
        sliders and an offset, so the dragged plane is kept as it is until the
        user moves a control - at which point the panel takes the description
        back. What the mouse supplies is a plane, not a method, so the method
        the user selected still shapes it.
        """
        if self._placed_plane is not None:
            return self._placed_plane
        return self.current_plane()

    def current_cut(self):
        """The cutting surface the plan uses: the placed one, else the controls'.

        A traced island or a drawn line is a whole surface, and the mouse that
        made it cannot be described by the sliders; either of them is kept until
        a control moves.
        """
        if self._placed_cut is not None:
            return self._placed_cut
        plane = self.base_plane()
        if plane is None:
            return None

        method = self.current_method
        if method == "multi_plane":
            hinge = in_plane_axes(plane.normal_array)[0]
            return MultiPlaneCut((plane,
                                  plane.rotated(hinge, self.method_sliders["multi_plane"].value)))
        if method == "spline":
            return SplineCut.ellipse(plane.point, plane.normal,
                                     radius_mm=self.method_sliders["spline"].value,
                                     sweep_mm=self.depth_slider.value)
        if method == "bezier":
            return BezierCut(plane, bulge_mm=self.method_sliders["bezier"].value)
        return plane

    @property
    def current_margin_mm(self) -> float:
        """0 mm means do not measure a margin at all."""
        return float(self.margin_spin.value())

    @property
    def processing(self) -> bool:
        """Whether a preview is being computed right now."""
        return self._processing

    @property
    def liver_to_divide(self):
        """The liver the next gesture is measured against.

        Sizing a cut by what is still there is what makes a second operation a
        second operation instead of a second attempt at the first: an island is
        swept across the remaining tissue and a drawn line takes the smaller
        half of it. With nothing confirmed this is the segmented liver itself.
        """
        return self._engine.history.remaining_mask()

    def visible_regions(self) -> dict:
        return {r: c.isChecked() for r, c in self.region_checks.items()}

    def set_centre(self, point) -> None:
        """Pivot the plane around a new point (the 2D crosshair)."""
        if point is None or self._engine is None:
            return
        self._centre = tuple(float(v) for v in point)
        self._placed_cut = None
        self._placed_plane = None
        self._show_method_parameters()
        self._emit_cut()

    # ---------------------------------------------------------- placed in 3D
    def place_plane(self, point, normal, announce: bool = True) -> None:
        """Adopt a plane the user dragged in the 3D view.

        The sliders cannot describe it: they are three tilts off an anatomical
        axis, and a free drag is neither. So the dragged plane becomes the
        panel's answer until a control moves, which takes the description back.
        The method is left alone - the mouse places a plane, and the surface the
        user selected still shapes it. `announce=False` follows the mouse
        without asking for a preview.
        """
        self._placed_plane = CuttingPlane(point=point, normal=normal)
        self._placed_cut = None
        self._show_method_parameters()
        if announce:
            self._emit_cut()

    def place_island(self, trace, normal) -> bool:
        """Cut out the loop the user traced on the capsule; False says why not.

        The island's size is whatever was drawn, so the radius and depth sliders
        have nothing to say about it and are hidden rather than shown lying.
        """
        if self._engine is None:
            return False
        try:
            self._placed_cut = cut_from_trace(
                trace, normal, self._engine.ct_volume, self.liver_to_divide)
        except ValueError as error:
            self.set_error(str(error))
            return False
        self._show_method("spline")
        self._emit_cut()
        return True

    def place_stroke(self, points, view_direction) -> bool:
        """Turn a line dragged across the liver into a plane; False says why not.

        The line and the direction it is swept along give the surface, and the
        tissue decides which side comes away: the smaller half, because a hand
        drawn across an organ asks for a specimen, not for the organ. The button
        under the sliders takes the other side if that guess is wrong.
        """
        if self._engine is None:
            return False
        try:
            self._placed_cut = cut_from_stroke(
                points, view_direction, self._engine.ct_volume,
                self.liver_to_divide)
        except ValueError as error:
            self.set_error(str(error))
            return False
        self._show_method("plane")
        self._emit_cut()
        return True

    def flip_side(self) -> None:
        """Take the other half of the surface, and ask what it would remove.

        Only a flat plane has an "other side": an island is the region that was
        drawn and a wedge is the two planes at once, so the button is off for
        them rather than promising something the surface cannot do.
        """
        cut = self.current_cut()
        if cut is None or not hasattr(cut, "flipped"):
            return
        if self._placed_cut is not None:
            self._placed_cut = cut.flipped()
        else:
            # The plane is what has a side: the selected method shapes it again
            # afterwards, so a bulged or hinged surface keeps doing what it did.
            self._placed_plane = self.base_plane().flipped()
        self._emit_cut()
        self.preview_requested.emit()

    # --------------------------------------------------------------- signals
    def _emit_cut(self) -> None:
        cut = self.current_cut()
        if cut is not None:
            self.cut_changed.emit(cut)

    def _on_control_moved(self, *_args) -> None:
        """A control moved: the panel, not the mouse, describes the cut again."""
        self._placed_cut = None
        self._placed_plane = None
        self._show_method_parameters()
        self._emit_cut()

    def _on_parameter_moved(self, *_args) -> None:
        """A method parameter moved: it reshapes the surface, plane included.

        The radius of an island or the bulge of a curved surface says nothing
        about where the plane sits, so a plane grabbed in the 3D view is not
        thrown away by a slider that only changes its shape.
        """
        self._emit_cut()

    def _on_method_changed(self, _index: int) -> None:
        """The whole surface is a different question now; the placed plane stays."""
        self._placed_cut = None
        self._show_method_parameters()
        self._emit_cut()

    def _on_margin_changed(self, _margin_mm: float) -> None:
        """The surface is unchanged, but the margin was part of the preview."""
        self._emit_cut()

    def _show_method(self, key: str) -> None:
        """Say which method a placed cut is, without the combo taking charge."""
        index = self.method_combo.findData(key)
        if index >= 0 and index != self.method_combo.currentIndex():
            self.method_combo.blockSignals(True)
            self.method_combo.setCurrentIndex(index)
            self.method_combo.blockSignals(False)
        self._show_method_parameters()

    def _show_method_parameters(self) -> None:
        """Only the sliders that describe the surface actually being used."""
        shown = () if self._placed_cut is not None \
            else self.method_parameters.get(self.current_method, ())
        for slider in (*self.method_sliders.values(), self.depth_slider):
            slider.setVisible(slider in shown)

    def _refresh_buttons(self) -> None:
        has_case = self._engine is not None
        ready = has_case and not self._processing
        self.preview_button.setEnabled(ready)
        self.confirm_button.setEnabled(ready and self._preview is not None
                                       and not self._confirmed)
        self.cancel_button.setEnabled(self._preview is not None or self._confirmed)
        # A cut nobody has previewed, and a plan nobody has confirmed, both have
        # nothing to write down; either one on its own is worth a report.
        self.export_button.setEnabled(ready
                                      and (self._preview is not None
                                           or self._plan is not None))
        self.flip_button.setEnabled(ready
                                    and hasattr(self.current_cut(), "flipped"))
        history = getattr(self._engine, "history", None)
        self.undo_button.setEnabled(ready and history is not None
                                    and history.can_undo)
        self.redo_button.setEnabled(ready and history is not None
                                    and history.can_redo)
        # A plan with nothing in it has nothing to take back out.
        self.reset_button.setEnabled(ready and history is not None
                                     and history.count > 0)

    def _describe_operations(self) -> str:
        """What has been accepted so far, in the order it was cut."""
        history = getattr(self._engine, "history", None)
        if history is None or not history.count:
            return HINT_NO_OPERATIONS
        return (f"{history.count} operation{'s' if history.count > 1 else ''} "
                f"accepted: " + ", ".join(operation.label
                                          for operation in history.operations))

    @staticmethod
    def _describe(result) -> str:
        lines = [f"<b>{result.cut_label}</b>"]
        lines.extend(_measurement_lines(result.measurements))
        lines.extend(
            f"<span style='color:{RESECTED_COLOR}'>{warning}</span>" for warning in result.warnings
        )
        if result.confirmed:
            lines.append("<span style='color:#2f9e5b'>Plan confirmed.</span>")
        return "<br>".join(lines)


def _measurement_lines(measurements: dict) -> list:
    """The plan §8.2 numbers, one line each; empty before Stage 4 ran.

    A plan of several operations reports twice, and deliberately so: the first
    block is what *this* cut does to the liver it was handed, the second is what
    the accepted plan adds up to against the organ as it was segmented. A future
    remnant is only ever defined against the whole liver, so the two numbers are
    not alternatives and the second one is the number that leaves the room.
    """
    if not measurements:
        return []
    lines = [
        f"Total liver: {measurements['total_liver_cm3']:.1f} cm³",
        f"Resected: {measurements['resected_cm3']:.1f} cm³ "
        f"({measurements['resected_percent']:.1f} %)",
        f"Remnant: {measurements['remaining_cm3']:.1f} cm³ "
        f"(FLR {measurements['flr_percent']:.1f} %)",
    ]
    if "safety_margin_mm" in measurements:
        lines.append(
            f"At risk: {measurements['margin_band_cm3']:.1f} cm³ of liver within "
            f"{measurements['safety_margin_mm']:.1f} mm of the surface"
        )
    operations = measurements.get("plan_operations")
    accepted = measurements.get("accepted_operations", 0)
    if operations and accepted:
        block = "Plan with this cut" if operations > accepted else "Plan so far"
        lines.append(
            f"<b>{block}</b> ({accepted} accepted operation"
            f"{'s' if accepted != 1 else ''}): "
            f"{measurements['plan_resected_cm3']:.1f} cm³ of "
            f"{measurements['original_liver_cm3']:.1f} cm³ taken, "
            f"{measurements['plan_remaining_cm3']:.1f} cm³ left "
            f"(FLR {measurements['plan_flr_percent']:.1f} %)")
    return lines
