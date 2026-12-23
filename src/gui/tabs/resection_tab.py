"""Resection tab: place a cutting plane through the liver and read the remnant.

Three methods: a plane (sliders / 3D widget), a freehand closed contour or a 3D
brush. UI only - the cut itself is done in src.resection_module and wired up in
ResectionController; the texts of the reports are in report_text.py. Plane controls
are debounced, so dragging a slider re-cuts the liver a few times per second
instead of on every pixel.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from src.gui.tabs import report_text
from src.gui.viewer.viewer_3d import RESECTION_COLORS
from src.resection_module import DISCLAIMER, LEVEL_COLORS, LIVER_CONDITIONS, PRESETS
from src.resection_module.brush import DEPTH_LIMITS_MM, RADIUS_LIMITS_MM

TILT_LIMIT_DEG = 60
OFFSET_STEP_MM = 0.5          # slider resolution
DEBOUNCE_MS = 60


class ResectionTab(QWidget):
    start_requested = Signal()
    clear_requested = Signal()
    save_requested = Signal()
    plane_changed = Signal()                     # debounced; read plane_controls()
    part_visibility_changed = Signal(str, bool)  # "retained" | "removed"
    part_opacity_changed = Signal(str, float)
    plane_visibility_changed = Signal(bool)
    widget_toggled = Signal(bool)
    threshold_changed = Signal()
    method_changed = Signal(str)                 # "plane" | "freehand"
    draw_toggled = Signal(bool)
    clear_contour_requested = Signal()
    freehand_cut_requested = Signal()
    validate_requested = Signal()
    brush_toggled = Signal(bool)
    brush_mode_changed = Signal(str)             # "cut" | "restore"
    brush_size_changed = Signal()                # read brush_radius() / brush_depth()
    undo_requested = Signal()
    redo_requested = Signal()
    reset_requested = Signal()
    highlight_toggled = Signal(bool)             # affected branches in the 3D view

    def __init__(self):
        super().__init__()
        self._offset_range = (-100.0, 100.0)
        self._save_warning = False
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(DEBOUNCE_MS)
        self._debounce.timeout.connect(self.plane_changed.emit)
        self._build_ui()
        self.set_active(False)
        self.set_available(False)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # ---- start / stop -------------------------------------------------
        top = QGroupBox("Virtual resection")
        top_layout = QVBoxLayout(top)
        self.info_label = QLabel("Load or run a liver segmentation first.")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("color:#666; font-size:11px;")
        buttons = QHBoxLayout()
        self.start_button = QPushButton("Start resection")
        self.clear_button = QPushButton("Clear")
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.clear_button)
        top_layout.addWidget(self.info_label)
        top_layout.addLayout(buttons)
        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("Method"))
        self.method_combo = QComboBox()
        self.method_combo.addItem("Plane", "plane")
        self.method_combo.addItem("Freehand contour", "freehand")
        self.method_combo.addItem("3D brush", "brush")
        method_row.addWidget(self.method_combo, 1)
        top_layout.addLayout(method_row)
        self.method_combo.currentIndexChanged.connect(self._on_method)
        self.start_button.clicked.connect(self.start_requested.emit)
        self.clear_button.clicked.connect(self.clear_requested.emit)

        # ---- plane --------------------------------------------------------
        self.plane_group = QGroupBox("Cutting plane")
        form = QFormLayout(self.plane_group)

        self.preset_combo = QComboBox()
        for key, preset in PRESETS.items():
            self.preset_combo.addItem(preset["label"], key)
        form.addRow("Orientation", self.preset_combo)

        self.offset_slider, self.offset_label = self._slider(-200, 200)
        form.addRow("Offset", self._row(self.offset_slider, self.offset_label))
        self.tilt_u_slider, self.tilt_u_label = self._slider(-TILT_LIMIT_DEG, TILT_LIMIT_DEG)
        form.addRow("Tilt 1", self._row(self.tilt_u_slider, self.tilt_u_label))
        self.tilt_v_slider, self.tilt_v_label = self._slider(-TILT_LIMIT_DEG, TILT_LIMIT_DEG)
        form.addRow("Tilt 2", self._row(self.tilt_v_slider, self.tilt_v_label))

        self.flip_check = QCheckBox("Swap removed / retained side")
        self.show_plane_check = QCheckBox("Show plane")
        self.show_plane_check.setChecked(True)
        self.widget_check = QCheckBox("Drag the plane in the 3D view")
        self.reset_button = QPushButton("Reset plane")
        form.addRow(self.flip_check)
        form.addRow(self.show_plane_check)
        form.addRow(self.widget_check)
        form.addRow(self.reset_button)

        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        for s in (self.offset_slider, self.tilt_u_slider, self.tilt_v_slider):
            s.valueChanged.connect(self._on_slider)
        self.flip_check.toggled.connect(self._on_slider)
        self.show_plane_check.toggled.connect(self.plane_visibility_changed.emit)
        self.widget_check.toggled.connect(self.widget_toggled.emit)
        self.reset_button.clicked.connect(self.reset_plane)

        # ---- freehand -----------------------------------------------------
        self.freehand_group = QGroupBox("Freehand contour")
        fl = QVBoxLayout(self.freehand_group)
        hint = QLabel(
            "1. Turn on <b>Draw</b>, rotate the liver so the region faces you "
            "(right/middle button, wheel).<br>"
            "2. Hold the <b>left</b> button and trace one closed loop on the liver.<br>"
            "3. The loop is cut straight away from you (along the view direction).")
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size:11px;")
        fl.addWidget(hint)
        row = QHBoxLayout()
        self.draw_button = QPushButton("Draw")
        self.draw_button.setCheckable(True)
        self.clear_contour_button = QPushButton("Clear contour")
        row.addWidget(self.draw_button)
        row.addWidget(self.clear_contour_button)
        fl.addLayout(row)
        self.through_check = QCheckBox("Cut through the whole liver")
        self.through_check.setChecked(True)
        self.depth_spin = QDoubleSpinBox()
        self.depth_spin.setRange(1.0, 300.0)
        self.depth_spin.setDecimals(0)
        self.depth_spin.setValue(30.0)
        self.depth_spin.setSuffix(" mm below the loop")
        self.depth_spin.setEnabled(False)
        fl.addWidget(self.through_check)
        fl.addWidget(self.depth_spin)
        self.cut_button = QPushButton("Cut along contour")
        self.cut_button.setEnabled(False)
        fl.addWidget(self.cut_button)
        self.contour_label = QLabel("No contour yet.")
        self.contour_label.setWordWrap(True)
        self.contour_label.setTextFormat(Qt.RichText)
        self.contour_label.setStyleSheet("font-size:11px;")
        fl.addWidget(self.contour_label)
        self.draw_button.toggled.connect(self._on_draw)
        self.clear_contour_button.clicked.connect(self.clear_contour_requested.emit)
        self.cut_button.clicked.connect(self.freehand_cut_requested.emit)
        self.through_check.toggled.connect(lambda on: self.depth_spin.setEnabled(not on))
        self.freehand_group.setVisible(False)

        # ---- brush --------------------------------------------------------
        self.brush_group = QGroupBox("3D brush")
        bl = QVBoxLayout(self.brush_group)
        bhint = QLabel(
            "<b>Left button</b>: cut (drag for a continuous stroke) &middot; "
            "<b>mouse</b>: move the brush &middot; <b>wheel</b>: radius &middot; "
            "<b>Ctrl+wheel</b>: depth &middot; <b>Ctrl+Z</b> / <b>Ctrl+Y</b>: undo / redo "
            "&middot; right / middle button: move the camera.<br>"
            "<b>Restore</b> paints removed tissue back. The original segmentation is never changed.")
        bhint.setWordWrap(True)
        bhint.setStyleSheet("font-size:11px;")
        bl.addWidget(bhint)
        self.brush_button = QPushButton("Brush")
        self.brush_button.setCheckable(True)
        bl.addWidget(self.brush_button)
        mode_row = QHBoxLayout()
        self.cut_mode_button = QPushButton("Cut")
        self.restore_mode_button = QPushButton("Restore")
        for b in (self.cut_mode_button, self.restore_mode_button):
            b.setCheckable(True)
            b.setAutoExclusive(True)
            mode_row.addWidget(b)
        self.cut_mode_button.setChecked(True)
        bl.addLayout(mode_row)
        size_form = QFormLayout()
        self.radius_spin = QDoubleSpinBox()
        self.radius_spin.setRange(*RADIUS_LIMITS_MM)
        self.radius_spin.setDecimals(1)
        self.radius_spin.setSingleStep(0.5)
        self.radius_spin.setValue(8.0)
        self.radius_spin.setSuffix(" mm")
        self.depth_brush_spin = QDoubleSpinBox()
        self.depth_brush_spin.setRange(*DEPTH_LIMITS_MM)
        self.depth_brush_spin.setDecimals(1)
        self.depth_brush_spin.setValue(10.0)
        self.depth_brush_spin.setSuffix(" mm")
        size_form.addRow("Radius", self.radius_spin)
        size_form.addRow("Depth", self.depth_brush_spin)
        bl.addLayout(size_form)
        hist_row = QHBoxLayout()
        self.undo_button = QPushButton("Undo")
        self.redo_button = QPushButton("Redo")
        self.reset_brush_button = QPushButton("Reset")
        self.reset_brush_button.setToolTip("Discard all strokes: back to the original liver.")
        for b in (self.undo_button, self.redo_button, self.reset_brush_button):
            hist_row.addWidget(b)
        bl.addLayout(hist_row)
        self.history_label = QLabel("No strokes yet.")
        self.history_label.setStyleSheet("font-size:11px; color:#444;")
        bl.addWidget(self.history_label)
        self.brush_button.toggled.connect(self._on_brush)
        self.cut_mode_button.toggled.connect(
            lambda on: self.brush_mode_changed.emit("cut" if on else "restore"))
        self.radius_spin.valueChanged.connect(lambda *_: self.brush_size_changed.emit())
        self.depth_brush_spin.valueChanged.connect(lambda *_: self.brush_size_changed.emit())
        self.undo_button.clicked.connect(self.undo_requested.emit)
        self.redo_button.clicked.connect(self.redo_requested.emit)
        self.reset_brush_button.clicked.connect(self.reset_requested.emit)
        self.brush_group.setVisible(False)

        # ---- display ------------------------------------------------------
        self.display_group = QGroupBox("Display")
        dform = QFormLayout(self.display_group)
        self.part_checks, self.part_opacity = {}, {}
        for part, text, color, opacity in (
            ("retained", "Retained (remnant)", RESECTION_COLORS["retained"], 100),
            ("removed", "Removed (resected)", RESECTION_COLORS["removed"], 35),
        ):
            check = QCheckBox(text)
            check.setChecked(True)
            check.setStyleSheet(f"QCheckBox {{ color: {color}; font-weight: bold; }}")
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(opacity)
            slider.setToolTip("Opacity")
            check.toggled.connect(lambda on, p=part: self.part_visibility_changed.emit(p, on))
            slider.valueChanged.connect(
                lambda v, p=part: self.part_opacity_changed.emit(p, v / 100.0))
            self.part_checks[part], self.part_opacity[part] = check, slider
            dform.addRow(check, slider)

        # ---- results ------------------------------------------------------
        self.results_group = QGroupBox("Volumes")
        rform = QFormLayout(self.results_group)
        self.total_value = QLabel("-")
        self.retained_value = QLabel("-")
        self.removed_value = QLabel("-")
        self.check_value = QLabel("-")
        self.check_value.setStyleSheet("color:#666; font-size:11px;")
        self.check_value.setWordWrap(True)
        rform.addRow("Functional liver", self.total_value)
        rform.addRow("Remnant (FLR)", self.retained_value)
        rform.addRow("Resected", self.removed_value)
        rform.addRow("Checks", self.check_value)

        self.condition_combo = QComboBox()
        for key, (label, _) in LIVER_CONDITIONS.items():
            self.condition_combo.addItem(label, key)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(5.0, 80.0)
        self.threshold_spin.setDecimals(0)
        self.threshold_spin.setSuffix(" % minimum FLR")
        self.threshold_spin.setValue(LIVER_CONDITIONS["normal"][1])
        rform.addRow("Parenchyma", self.condition_combo)
        rform.addRow("Threshold", self.threshold_spin)
        self.condition_combo.currentIndexChanged.connect(self._on_condition)
        self.threshold_spin.valueChanged.connect(lambda *_: self.threshold_changed.emit())

        self.state_label = QLabel("")
        self.state_label.setWordWrap(True)
        self.state_label.setStyleSheet("font-size:11px;")
        rform.addRow(self.state_label)
        self.validate_button = QPushButton("Validate && create masks")
        self.validate_button.setToolTip(
            "Split the meshes, rasterise the removed region on the CT grid onto the "
            "original liver segmentation, and check closure, components and volumes.")
        self.validate_button.clicked.connect(self.validate_requested.emit)
        rform.addRow(self.validate_button)
        self.validation_label = QLabel("")
        self.validation_label.setWordWrap(True)
        self.validation_label.setTextFormat(Qt.RichText)
        self.validation_label.setStyleSheet("font-size:11px;")
        rform.addRow(self.validation_label)

        self.safety_label = QLabel("")
        self.safety_label.setWordWrap(True)
        self.safety_label.setAlignment(Qt.AlignCenter)
        rform.addRow(self.safety_label)

        self.save_button = QPushButton("Save resection")
        self.save_button.clicked.connect(self.save_requested.emit)
        rform.addRow(self.save_button)
        self.save_label = QLabel("")
        self.save_label.setWordWrap(True)
        self.save_label.setStyleSheet("font-size:11px;")
        rform.addRow(self.save_label)
        note = QLabel(DISCLAIMER)
        note.setStyleSheet("color:#888; font-size:10px;")
        rform.addRow(note)

        # ---- cut assessment (all methods; planes also before validation) ---
        self.assessment_group = QGroupBox("Cut assessment (vessels)")
        al = QVBoxLayout(self.assessment_group)
        self.level_label = QLabel("")
        self.level_label.setWordWrap(True)
        self.level_label.setAlignment(Qt.AlignCenter)
        al.addWidget(self.level_label)
        self.highlight_check = QCheckBox("Highlight affected branches in 3D")
        self.highlight_check.setChecked(True)
        self.highlight_check.setToolTip(
            "Drawn over the liver, in the colour of their level:\n"
            "tubes = branches of the remnant that are cut off from their root,\n"
            "or major vessels close to the cut; balls = where a vessel is cut.")
        self.highlight_check.toggled.connect(self.highlight_toggled.emit)
        al.addWidget(self.highlight_check)
        self.assessment_label = QLabel("")
        self.assessment_label.setWordWrap(True)
        self.assessment_label.setTextFormat(Qt.RichText)
        self.assessment_label.setStyleSheet("font-size:11px;")
        al.addWidget(self.assessment_label)

        # ---- vessels & tumour (all methods, after validation) --------------
        self.vessel_group = QGroupBox("Vessels && tumour")
        vl = QVBoxLayout(self.vessel_group)
        self.vessel_label = QLabel("Validate a cut to analyse the vessels and the tumour.")
        self.vessel_label.setWordWrap(True)
        self.vessel_label.setTextFormat(Qt.RichText)
        self.vessel_label.setStyleSheet("font-size:11px;")
        vl.addWidget(self.vessel_label)

        for w in (top, self.plane_group, self.freehand_group, self.brush_group,
                  self.display_group, self.assessment_group, self.results_group,
                  self.vessel_group):
            layout.addWidget(w)
        layout.addStretch()

    @staticmethod
    def _slider(lo, hi):
        slider = QSlider(Qt.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(0)
        label = QLabel()
        label.setMinimumWidth(62)
        label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        return slider, label

    @staticmethod
    def _row(*widgets):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        for x in widgets:
            h.addWidget(x)
        return w

    # ------------------------------------------------------------- state
    def set_available(self, available: bool, message: str = "") -> None:
        """Enable 'Start' when a liver mask exists."""
        self.start_button.setEnabled(available)
        self.info_label.setText(message or (
            "Place a plane through the liver. The plane normal points to the "
            "part that is removed." if available
            else "Load or run a liver segmentation first."))

    def set_active(self, active: bool) -> None:
        for w in (self.plane_group, self.freehand_group, self.brush_group, self.display_group,
                  self.results_group, self.assessment_group, self.vessel_group,
                  self.clear_button):
            w.setEnabled(active)
        if not active:
            self.set_brush_on(False, emit=False)
            self.show_vessel_analysis(None)
            self.show_cut_assessment(None)
            self.set_drawing(False, emit=False)
            self.set_contour_report(None)
            self.widget_check.blockSignals(True)
            self.widget_check.setChecked(False)
            self.widget_check.blockSignals(False)
            self.safety_label.setText("")
            self.safety_label.setStyleSheet("")
            for lbl in (self.total_value, self.retained_value, self.removed_value, self.check_value):
                lbl.setText("-")

    def set_offset_range(self, lo_mm: float, hi_mm: float) -> None:
        """Offset slider range in mm (liver extent along the current normal + margin)."""
        self._offset_range = (lo_mm, hi_mm)
        self.offset_slider.blockSignals(True)
        self.offset_slider.setRange(int(round(lo_mm / OFFSET_STEP_MM)),
                                    int(round(hi_mm / OFFSET_STEP_MM)))
        self.offset_slider.blockSignals(False)
        self._update_labels()

    # ------------------------------------------------------------- plane
    def preset(self) -> str:
        return self.preset_combo.currentData()

    def plane_controls(self) -> dict:
        return dict(
            preset=self.preset(),
            offset_mm=self.offset_slider.value() * OFFSET_STEP_MM,
            tilt_u_deg=float(self.tilt_u_slider.value()),
            tilt_v_deg=float(self.tilt_v_slider.value()),
            flip=self.flip_check.isChecked(),
        )

    def set_plane_controls(self, offset_mm, tilt_u_deg, tilt_v_deg, emit=True) -> None:
        """Set sliders (e.g. after a drag in 3D). Values outside the ranges are clamped."""
        for slider, value in ((self.offset_slider, offset_mm / OFFSET_STEP_MM),
                              (self.tilt_u_slider, tilt_u_deg),
                              (self.tilt_v_slider, tilt_v_deg)):
            slider.blockSignals(True)
            slider.setValue(int(round(value)))
            slider.blockSignals(False)
        self._update_labels()
        if emit:
            self._debounce.start()

    def reset_plane(self) -> None:
        self.set_plane_controls(0.0, 0.0, 0.0)

    def _on_preset_changed(self, *_):
        # New orientation: the main window recomputes the offset range.
        self.set_plane_controls(0.0, 0.0, 0.0)

    def _on_slider(self, *_):
        self._update_labels()
        self._debounce.start()

    def _update_labels(self) -> None:
        self.offset_label.setText(f"{self.offset_slider.value() * OFFSET_STEP_MM:+.1f} mm")
        self.tilt_u_label.setText(f"{self.tilt_u_slider.value():+d} deg")
        self.tilt_v_label.setText(f"{self.tilt_v_slider.value():+d} deg")

    # ------------------------------------------------------------- method
    def method(self) -> str:
        return self.method_combo.currentData()

    def _on_method(self, *_):
        method = self.method()
        self.plane_group.setVisible(method == "plane")
        self.freehand_group.setVisible(method == "freehand")
        self.brush_group.setVisible(method == "brush")
        if method != "freehand":
            self.set_drawing(False)
        if method != "brush":
            self.set_brush_on(False)
        self.show_vessel_analysis(None)
        self.clear_results()
        self.method_changed.emit(self.method())

    # ------------------------------------------------------------- brush
    def _on_brush(self, on):
        self.brush_button.setText("Brushing... (click to stop)" if on else "Brush")
        self.brush_toggled.emit(on)

    def set_brush_on(self, on: bool, emit: bool = True) -> None:
        if self.brush_button.isChecked() == on:
            return
        self.brush_button.blockSignals(not emit)
        self.brush_button.setChecked(on)
        self.brush_button.setText("Brushing... (click to stop)" if on else "Brush")
        self.brush_button.blockSignals(False)

    def brush_mode(self) -> str:
        return "cut" if self.cut_mode_button.isChecked() else "restore"

    def brush_radius(self) -> float:
        return float(self.radius_spin.value())

    def brush_depth(self) -> float:
        return float(self.depth_brush_spin.value())

    def set_brush_size(self, radius=None, depth=None) -> None:
        """Sync spin boxes after the mouse wheel changed the brush (no signal)."""
        for spin, value in ((self.radius_spin, radius), (self.depth_brush_spin, depth)):
            if value is not None:
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)

    def set_history(self, n_undo: int, n_redo: int, removed_ml: float = 0.0) -> None:
        self.undo_button.setEnabled(n_undo > 0)
        self.redo_button.setEnabled(n_redo > 0)
        self.reset_brush_button.setEnabled(n_undo > 0 or n_redo > 0)
        self.history_label.setText(
            f"{n_undo} stroke(s)" + (f", {n_redo} to redo" if n_redo else "")
            + f" &middot; {removed_ml:.1f} mL removed" if n_undo or n_redo else "No strokes yet.")

    # ------------------------------------------------------ cut assessment
    def show_cut_assessment(self, assessment, message=None, checking=False) -> None:
        """assessment: CutAssessment, or None (then the vessels are not assessed)."""
        if assessment is None:
            if checking:
                self._show_level(None, "Checking the vessels...")
                self.assessment_label.setText("You can keep working; the newest cut is checked.")
            elif message:
                self._show_level("UNKNOWN", "UNKNOWN")
                self.assessment_label.setText(escape(message))
            else:
                self._show_level(None, "Not assessed yet")
                self.assessment_label.setText("Planes are checked when they stop moving; other "
                                              "cuts when they are validated.")
            return
        self._show_level(assessment.level, f"{assessment.level} - {assessment.stage}")
        self.assessment_label.setText(report_text.assessment(assessment))

    def _show_level(self, level, text) -> None:
        self.level_label.setText(text)
        self.level_label.setStyleSheet(
            "color:#666; padding:4px;" if level is None else
            f"background:{LEVEL_COLORS[level]}; color:white; font-weight:bold; "
            "padding:4px; border-radius:4px;")

    def set_save_note(self, text: str, warning: bool = False) -> None:
        self._save_warning = warning
        self.save_label.setText(text)
        self.save_label.setStyleSheet(
            f"font-size:11px; color:{LEVEL_COLORS['CRITICAL'] if warning else '#444'};")

    def clear_save_note(self) -> None:
        """The cut changed. A warning stays until the next save."""
        if not self._save_warning:
            self.set_save_note("")

    # ------------------------------------------------------------- vessels
    def show_vessel_analysis(self, analysis, missing_message=None) -> None:
        if analysis is None:
            self.vessel_label.setText(missing_message or
                                      "Validate a cut to analyse the vessels and the tumour.")
            return
        self.vessel_label.setText(report_text.vessel_analysis(analysis))

    # ------------------------------------------------------------- freehand
    def _on_draw(self, on):
        self.draw_button.setText("Drawing... (click to stop)" if on else "Draw")
        self.draw_toggled.emit(on)

    def set_drawing(self, on: bool, emit: bool = True) -> None:
        if self.draw_button.isChecked() == on:
            return
        if not emit:
            self.draw_button.blockSignals(True)
        self.draw_button.setChecked(on)
        self.draw_button.setText("Drawing... (click to stop)" if on else "Draw")
        self.draw_button.blockSignals(False)

    def freehand_depth(self):
        """None = through the whole liver, else depth in mm below the loop."""
        return None if self.through_check.isChecked() else float(self.depth_spin.value())

    def set_contour_report(self, report) -> None:
        self.contour_label.setText("No contour yet." if report is None else report_text.contour(report))
        self.cut_button.setEnabled(report is not None and report.passed)

    def set_validation_report(self, report) -> None:
        if report is None:
            self.validation_label.setText("")
            return
        self.validation_label.setText(report_text.validation(report))

    def set_validated_state(self, validated: bool, can_validate: bool = True) -> None:
        self.validate_button.setEnabled(can_validate and not validated)
        if validated:
            self.state_label.setText("<b style='color:#2e7d32'>Volumes from validated voxel masks "
                                     "(original segmentation).</b>")
        else:
            self.state_label.setText("Preview volumes. Click <b>Validate &amp; create masks</b> "
                                     "to rasterise the cut onto the original segmentation.")
            self.set_validation_report(None)

    # ------------------------------------------------------------- results
    def clear_results(self) -> None:
        for lbl in (self.total_value, self.retained_value, self.removed_value, self.check_value):
            lbl.setText("-")
        self.state_label.setText("")
        self.validation_label.setText("")
        self.validate_button.setEnabled(False)
        self.safety_label.setText("")
        self.safety_label.setStyleSheet("")

    def threshold_percent(self) -> float:
        return float(self.threshold_spin.value())

    def condition(self) -> str:
        return self.condition_combo.currentData()

    def _on_condition(self, *_):
        self.threshold_spin.setValue(LIVER_CONDITIONS[self.condition()][1])

    def show_result(self, result, safety) -> None:
        pct = 100 * result.remnant_fraction
        total = f"{result.total_ml:.0f} mL"
        if result.tumor_excluded:
            total += f"  (tumour {result.tumor_ml:.0f} mL excluded)"
        self.total_value.setText(total)
        self.retained_value.setText(f"{result.retained_ml:.0f} mL  ({pct:.1f} %)")
        self.removed_value.setText(f"{result.removed_ml:.0f} mL  ({100 - pct:.1f} %)")
        closed = result.retained_closed and result.removed_closed
        self.check_value.setText(
            ("both surfaces closed" if closed else "WARNING: a cut surface is not closed")
            + f"; mesh vs voxel remnant {100 * result.mesh_voxel_rel_diff:+.1f} pp")
        self.save_button.setEnabled(True)
        self.show_safety(safety)

    def show_safety(self, safety) -> None:
        self.safety_label.setText(safety.message)
        self.safety_label.setStyleSheet(
            f"background:{safety.color}; color:white; font-weight:bold; "
            "padding:6px; border-radius:4px;")
