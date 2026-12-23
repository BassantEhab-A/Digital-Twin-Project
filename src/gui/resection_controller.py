"""The virtual resection workflow: cut, check the vessels, validate, save.

Connects the Resection tab and the 3D view to src.resection_module. Owns the state
of the current resection; the main window only starts and ends it with the case.
"""
import numpy as np
import vtk
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QMessageBox

from src.gui.background import BackgroundRunner
from src.mesh_module.surface import build_surface
from src.mesh_module.validation import mesh_volume_ml
from src.resection_module import (EXPERT_KEYS, PRESETS, BrushSession, CutContext, CutPlane,
                                  ResectionResult, Stroke, VoxelVolumeCalculator, analyze_vessels,
                                  assess_cut, assess_remnant, closed_or_empty,
                                  controls_from_plane, densify_samples, export_resection,
                                  finalize_brush, finalize_plane_cut, plane_from_controls, resect,
                                  select_vessels, unknown_report)
from src.resection_module.freehand import (ExtrusionCut, SurfaceRayCaster, build_contour,
                                           contour_polydata, freehand_resect, validate_contour)

OFFSET_MARGIN_MM = 10.0        # plane may travel this far beyond the liver
PREVIEW_CHECK_DELAY_MS = 250   # the plane must rest this long before the vessel check


class ResectionController(QObject):
    """One resection at a time, on the liver mask of the current case."""

    message = Signal(str)          # for the status bar
    started = Signal()             # a resection began: show its tab

    def __init__(self, case_manager, viewer, tab, window):
        """window : parent of the dialogs and of the keyboard shortcuts."""
        super().__init__(window)
        self.case_manager = case_manager
        self.viewer = viewer
        self.tab = tab
        self._window = window

        # Active resection: liver surface, voxel calculator, last cut. None = no resection.
        self.resection = None
        self._plane_check = QTimer(self)
        self._plane_check.setSingleShot(True)
        self._plane_check.setInterval(PREVIEW_CHECK_DELAY_MS)
        self._plane_check.timeout.connect(self._check_plane_on_graph)
        # Vessel checks take seconds on a real case: never in the GUI thread.
        self._vessel_checks = BackgroundRunner(self)
        self._vessel_checks.finished.connect(self._on_vessels_checked)
        self._connect_tab()

    def _connect_tab(self):
        rt = self.tab
        rt.start_requested.connect(self.start_resection)
        rt.clear_requested.connect(self.end_resection)
        rt.save_requested.connect(self.save_resection)
        rt.plane_changed.connect(self._apply_resection_plane)
        rt.preset_combo.currentIndexChanged.connect(self._update_offset_range)
        rt.threshold_changed.connect(self._refresh_safety)
        rt.part_visibility_changed.connect(self.viewer.view_3d.set_resection_part_visible)
        rt.part_opacity_changed.connect(self.viewer.view_3d.set_resection_opacity)
        rt.plane_visibility_changed.connect(self.viewer.view_3d.set_plane_visible)
        rt.widget_toggled.connect(self._toggle_plane_widget)
        rt.method_changed.connect(self._on_resection_method_changed)
        rt.draw_toggled.connect(self._toggle_freehand_drawing)
        rt.clear_contour_requested.connect(self._clear_contour)
        rt.freehand_cut_requested.connect(self.apply_freehand_cut)
        rt.validate_requested.connect(self.validate_resection)
        rt.brush_toggled.connect(self._toggle_brush)
        rt.brush_mode_changed.connect(lambda mode: self.viewer.view_3d.brush.set(mode=mode))
        rt.brush_size_changed.connect(lambda: self.viewer.view_3d.brush.set(
            radius=rt.brush_radius(), depth=rt.brush_depth()))
        rt.undo_requested.connect(self.brush_undo)
        rt.redo_requested.connect(self.brush_redo)
        rt.reset_requested.connect(self.brush_reset)
        rt.highlight_toggled.connect(self.viewer.view_3d.set_vessel_flags_visible)
        # Keyboard: Ctrl+Z undo, Ctrl+Y / Ctrl+Shift+Z redo (brush strokes)
        for keys, slot in ((QKeySequence.Undo, self.brush_undo),
                           (QKeySequence("Ctrl+Y"), self.brush_redo),
                           (QKeySequence("Ctrl+Shift+Z"), self.brush_redo)):
            QShortcut(keys, self._window, activated=slot)
        rt.part_visibility_changed.connect(self._on_part_visibility)

    def shutdown(self):
        """Wait for a running vessel check; call before the viewer is closed."""
        self._vessel_checks.shutdown()

    def refresh_availability(self):
        liver = self.case_manager.masks.get("liver")
        available = liver is not None and bool(liver.voxel_data.any())
        if self.resection is None:
            self.tab.set_available(available)

    def start_resection(self):
        """Cut the liver surface with the plane from the Resection tab."""
        liver = self.case_manager.masks.get("liver")
        if liver is None or not liver.voxel_data.any():
            QMessageBox.information(self._window, "Resection", "No liver segmentation is loaded.")
            return
        try:
            self.message.emit("Preparing the liver surface for resection...")
            surface = self.viewer.view_3d.get_mesh("liver")
            if surface is None or surface.n_points == 0:
                raise RuntimeError("The liver surface could not be built.")
            # Volumes always come from the ORIGINAL segmentation (never from
            # the smoothed mesh), minus tumour voxels when a tumour mask is loaded.
            voxels = VoxelVolumeCalculator(liver, self.case_manager.masks.get("liver_tumor"))
        except Exception as error:
            QMessageBox.critical(self._window, "Unable to Start Resection", str(error))
            self.message.emit("Resection could not be started.")
            return

        self.end_resection()                   # started again: forget the previous cut
        b = surface.bounds
        size = 1.3 * max(b[1] - b[0], b[3] - b[2], b[5] - b[4])
        pad = 0.15 * size
        self.resection = dict(
            surface=surface, voxels=voxels, center=voxels.center, result=None,
            liver_mask=liver,                 # ORIGINAL segmentation, CT grid
            caster=None, contour=None, contour_report=None, cut_surface=None,
            brush=None, assessment=None,
            cut_context=None,                 # built and used by the vessel checks only
            check=None,                       # token of the vessel check being waited for
            save_waiting=False,               # save as soon as that check is finished
            plane_size=size,
            widget_bounds=(b[0] - pad, b[1] + pad, b[2] - pad, b[3] + pad, b[4] - pad, b[5] + pad),
        )
        tab = self.tab
        tab.set_active(True)
        tab.set_available(True, "Resecting the liver. Move the plane; the normal "
                                "points to the part that is removed.")
        self._update_offset_range()
        tab.reset_plane()
        self._on_resection_method_changed(tab.method())
        self.started.emit()

    def end_resection(self):
        """Forget the current cut and show the whole liver again."""
        if self.resection is None:
            return
        self._set_assessment(None)             # also reports a save that was waiting
        self.resection = None
        self._plane_check.stop()
        self._vessel_checks.cancel_waiting()
        self.viewer.set_extra_overlay("resection_removed", None)
        self.viewer.view_3d.clear_resection()
        self.tab.set_active(False)
        self.tab.set_available(
            self.case_manager.masks.get("liver") is not None)

    def _update_offset_range(self, *_):
        if self.resection is None:
            return
        normal = PRESETS[self.tab.preset()]["normal"]
        lo, hi = self.resection["voxels"].extent_along(normal)
        self.tab.set_offset_range(lo - OFFSET_MARGIN_MM, hi + OFFSET_MARGIN_MM)

    def _current_plane(self):
        controls = self.tab.plane_controls()
        return plane_from_controls(center=self.resection["center"], **controls)

    def _apply_resection_plane(self):
        if self.resection is None or self.tab.method() != "plane":
            return
        try:
            plane = self._current_plane()
            result = resect(self.resection["surface"], plane, self.resection["voxels"])
        except Exception as error:
            self.message.emit(f"Cut failed: {error}")
            return
        self.resection["result"] = result          # preview until validated
        self.viewer.set_extra_overlay("resection_removed", None)
        self.tab.set_validated_state(False)

        view = self.viewer.view_3d
        view.set_cut_plane(plane.origin, plane.normal, self.resection["plane_size"],
                           self.resection["widget_bounds"])
        view.set_resection(result.retained, result.removed)
        self._set_assessment(None)
        self._refresh_safety()
        self._plane_check.start()

    # ---- cut assessment (vessels) -------------------------------------------
    def _check_vessels(self, cut, result=None):
        """Assess a CutPlane or a removed mask in the background.

        result : the validated ResectionResult; its vessels and tumour are then
                 analysed too. The answer arrives in _on_vessels_checked.
        """
        r = self.resection
        self._set_assessment(None, checking=True)
        r["check"] = token = object()
        case = self.case_manager.snapshot()

        def job():
            assessment = analysis = None
            errors = {}
            try:
                if r["cut_context"] is None:        # once per resection
                    graphs, missing = case.get_vascular_graphs()
                    r["cut_context"] = CutContext(r["liver_mask"], graphs, case.get_segment_map(),
                                                  case.masks.get("liver_tumor"), missing)
                assessment = assess_cut(r["cut_context"], cut)
            except Exception as error:
                errors["assessment"] = f"Cut assessment failed: {error}"
            if result is not None:
                try:
                    analysis = _analyse_vessels(case, result)
                except Exception as error:
                    errors["analysis"] = f"Vessel analysis failed: {error}"
            return assessment, analysis, errors

        self._vessel_checks.submit(token, job)

    def _on_vessels_checked(self, token, outcome, error):
        r = self.resection
        if r is None or token is not r["check"]:
            return                                  # the cut changed meanwhile
        assessment, analysis, errors = outcome or (
            None, None, {"assessment": f"Cut assessment failed: {error}"})
        waiting, r["save_waiting"] = r["save_waiting"], False
        self._set_assessment(assessment, errors.get("assessment"))
        result = r["result"]
        if result.validated:
            result.extra["cut_assessment"] = (
                _json_safe(assessment.to_dict()) if assessment else
                unknown_report(errors["assessment"]))
            if analysis is not None:
                result.extra["vascular_analysis"] = _json_safe(analysis)
            self.tab.show_vessel_analysis(analysis, errors.get("analysis"))
        self._update_safety()
        if waiting:
            self._write_resection()

    def _set_assessment(self, assessment, message=None, checking=False):
        """Show an assessment, or None as soon as the cut it belongs to has changed."""
        r = self.resection
        r["assessment"], r["check"] = assessment, None
        if r["save_waiting"]:
            r["save_waiting"] = False
            self.tab.set_save_note(
                "NOT saved: the cut was changed before its vessel check was finished.", True)
        elif assessment is None:
            self.tab.clear_save_note()
        self.tab.show_cut_assessment(assessment, message, checking)
        self.viewer.view_3d.show_vessel_flags(assessment)

    def _check_plane_on_graph(self):
        """Fast check of a plane that is not validated yet."""
        r = self.resection
        if (r is None or self.tab.method() != "plane" or r["result"] is None
                or r["result"].validated):
            return
        self._check_vessels(r["result"].plane)

    def _refresh_safety(self, *_):
        """Update the FLR label and announce the remnant in the status bar."""
        safety = self._update_safety()
        if safety is None:
            return
        result = self.resection["result"]
        self.message.emit(
            f"Remnant {result.retained_ml:.0f} mL ({100 * result.remnant_fraction:.1f} %) - "
            f"{safety.level.upper().replace('_', ' ')}")

    def _update_safety(self):
        if self.resection is None or self.resection["result"] is None:
            return None
        result = self.resection["result"]
        assessment = self.resection["assessment"]
        safety = assess_remnant(result.remnant_fraction,
                                self.tab.threshold_percent(),
                                assessment.level if assessment else None)
        self.resection["safety"] = safety
        self.tab.show_result(result, safety)
        return safety

    # ---- method switch ----------------------------------------------------
    def _on_resection_method_changed(self, method):
        if self.resection is None:
            return
        view = self.viewer.view_3d
        self.resection["result"] = None
        self.tab.clear_results()
        self._set_assessment(None)
        view.brush.stop()
        if method == "plane":
            view.freehand.stop()
            view.show_contour(None)
            view.show_cut_surface(None)
            self._apply_resection_plane()
        elif method == "brush":
            self.tab.widget_check.setChecked(False)
            view.disable_plane_widget()
            view.clear_cut_plane()
            view.freehand.stop()
            view.show_contour(None)
            view.show_cut_surface(None)
            if self.resection["brush"] is None:
                try:
                    self.resection["brush"] = BrushSession(self.resection["liver_mask"],
                                                           self.case_manager.ct_volume)
                except Exception as error:
                    QMessageBox.critical(self._window, "Brush Unavailable", str(error))
                    self.tab.method_combo.setCurrentIndex(0)
                    return
            self._brush_refresh()               # earlier strokes are kept
        else:
            self.tab.widget_check.setChecked(False)   # widget also uses left-drag
            view.disable_plane_widget()
            view.clear_cut_plane()
            self._show_uncut_liver()
            if self.resection["contour"] is not None:
                c = self.resection["contour"]
                view.show_contour(c.points, c.direction, self.resection["contour_report"].passed)

    def _show_uncut_liver(self):
        """Whole liver (as the 'retained' part) while drawing a new contour."""
        self.viewer.set_extra_overlay("resection_removed", None)
        self.viewer.view_3d.set_resection(self.resection["surface"], vtk.vtkPolyData())
        self.viewer.view_3d.show_cut_surface(None)
        self.resection["result"] = None
        self.tab.clear_results()
        self._set_assessment(None)

    # ---- freehand -----------------------------------------------------------
    def _freehand_caster(self):
        if self.resection["caster"] is None:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.resection["caster"] = SurfaceRayCaster(self.resection["surface"])
            finally:
                QApplication.restoreOverrideCursor()
        return self.resection["caster"]

    def _toggle_freehand_drawing(self, enabled):
        if self.resection is None:
            return
        view = self.viewer.view_3d
        if enabled:
            if self.resection["result"] is not None:     # drawing again: start from the whole liver
                self._show_uncut_liver()
            view.start_freehand(self._freehand_caster(), self._on_stroke_finished)
            self.message.emit("Drawing: trace a closed loop on the liver with the left button.")
        else:
            view.freehand.stop()

    def _on_stroke_finished(self, raw_points, direction):
        """Mouse released: build and validate the closed contour."""
        caster = self._freehand_caster()
        contour = build_contour(raw_points, direction, caster)
        report = validate_contour(contour, caster)
        self.resection.update(contour=contour, contour_report=report)
        self.viewer.view_3d.show_contour(contour.points, contour.direction, report.passed)
        self.tab.set_contour_report(report)
        self.message.emit(
            "Contour valid - click 'Cut along contour'." if report.passed
            else "Contour not valid: " + " ".join(report.messages))

    def _clear_contour(self):
        if self.resection is None:
            return
        self.resection.update(contour=None, contour_report=None, cut_surface=None)
        self.viewer.view_3d.show_contour(None)
        self._show_uncut_liver()
        self.tab.set_contour_report(None)

    def apply_freehand_cut(self):
        r = self.resection
        if r is None or r["contour"] is None or not r["contour_report"].passed:
            return
        self.tab.set_drawing(False)          # give the mouse back to the camera
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.message.emit("Cutting along the contour...")
        try:
            cut = ExtrusionCut(r["contour"], self.tab.freehand_depth())
            result, cut_surface, report = freehand_resect(
                r["surface"], r["liver_mask"], cut, self._freehand_caster(),
                ct_volume=self.case_manager.ct_volume,
                tumor_volume=self.case_manager.masks.get("liver_tumor"))
        except Exception as error:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self._window, "Freehand Cut Failed", str(error))
            return
        QApplication.restoreOverrideCursor()

        r.update(result=result, cut_surface=cut_surface)
        view = self.viewer.view_3d
        view.set_resection(result.retained, result.removed)
        view.show_cut_surface(cut_surface)
        self.tab.set_contour_report(r["contour_report"])
        self._show_validated(result)
        if not report.passed:
            self.message.emit("Cut done, but validation FAILED: " + " ".join(report.messages))

    # ---- brush ------------------------------------------------------------
    def _toggle_brush(self, enabled):
        if self.resection is None or self.resection["brush"] is None:
            return
        view, tab = self.viewer.view_3d, self.tab
        if enabled:
            view.start_brush(tab.brush_radius(), tab.brush_depth(), tab.brush_mode(),
                             on_stroke=self._on_brush_stroke,
                             on_radius=lambda r: tab.set_brush_size(radius=r),
                             on_depth=lambda d: tab.set_brush_size(depth=d))
        else:
            view.brush.stop()

    def _on_brush_stroke(self, points, directions):
        session, tab = self.resection["brush"], self.tab
        pts, dirs = densify_samples(points, directions, tab.brush_radius())
        stroke = Stroke(tab.brush_mode(), pts, dirs, tab.brush_radius(), tab.brush_depth())
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            changed = session.apply(stroke)
            self._brush_refresh()
        finally:
            QApplication.restoreOverrideCursor()
        verb = "removed" if stroke.mode == "cut" else "restored"
        self.message.emit(f"Stroke {len(session.history)}: {changed * session.voxel_ml:.1f} mL {verb}.")

    def _brush_refresh(self):
        """Re-mesh both parts from the brush masks and update the volumes (preview)."""
        r = self.resection
        session, view, tab = r["brush"], self.viewer.view_3d, self.tab
        if not session.removed.any():
            retained, removed = r["surface"], vtk.vtkPolyData()      # untouched original mesh
            self.viewer.set_extra_overlay("resection_removed", None)
        else:
            retained = build_surface(session.remnant_mask.voxel_data, *session.geometry)
            removed = build_surface(session.removed_mask.voxel_data, *session.geometry)
            if tab.part_checks["removed"].isChecked():
                self.viewer.set_extra_overlay("resection_removed", session.removed_mask)
        view.set_resection(retained, removed)
        vol = session.volumes(self.case_manager.masks.get("liver_tumor"))
        r["result"] = ResectionResult(
            plane=None, retained=retained, removed=removed,
            retained_mesh_ml=mesh_volume_ml(retained), removed_mesh_ml=mesh_volume_ml(removed),
            retained_closed=closed_or_empty(retained),
            removed_closed=closed_or_empty(removed),
            total_ml=vol["total_ml"], retained_ml=vol["retained_ml"], removed_ml=vol["removed_ml"],
            tumor_excluded=vol["tumor_excluded"], tumor_ml=vol["tumor_ml"],
            extra=dict(method="brush"))
        tab.set_history(len(session.history), len(session.redo_stack), vol["removed_ml"])
        self._set_assessment(None)
        self._refresh_safety()
        tab.set_validated_state(False, can_validate=bool(session.removed.any()))
        tab.show_vessel_analysis(None)

    def _brush_active(self):
        return (self.resection is not None and self.resection["brush"] is not None
                and self.tab.method() == "brush")

    def brush_undo(self):
        if self._brush_active() and self.resection["brush"].undo():
            self._brush_refresh()
            self.message.emit("Undo.")

    def brush_redo(self):
        if self._brush_active() and self.resection["brush"].redo():
            self._brush_refresh()
            self.message.emit("Redo.")

    def brush_reset(self):
        if not self._brush_active():
            return
        if QMessageBox.question(self._window, "Reset brush",
                                "Discard all brush strokes and return to the original liver?"
                                ) != QMessageBox.Yes:
            return
        self.resection["brush"].reset()
        self._brush_refresh()
        self.message.emit("Brush reset - original liver restored.")

    # ---- validation + masks ------------------------------------------------
    def validate_resection(self):
        """Split + validate the current cut and rasterise it onto the original mask."""
        r = self.resection
        if r is None:
            return False
        if r["result"] is not None and r["result"].validated:
            return True
        if self.tab.method() == "freehand":
            self.apply_freehand_cut()
            return r["result"] is not None and r["result"].validated
        if self.tab.method() == "brush":
            if r["brush"] is None or not r["brush"].removed.any():
                return False
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.message.emit("Validating the brush resection...")
            try:
                result = finalize_brush(r["brush"], r["surface"], r["liver_mask"],
                                        self.case_manager.masks.get("liver_tumor"))
            except Exception as error:
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self._window, "Validation Failed", str(error))
                return False
            QApplication.restoreOverrideCursor()
            r["result"] = result
            self.viewer.view_3d.set_resection(result.retained, result.removed)
            self._show_validated(result)
            return True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.message.emit("Validating the cut and creating masks...")
        try:
            result = finalize_plane_cut(
                r["surface"], r["liver_mask"], self.case_manager.ct_volume,
                self._current_plane(), preview=r["result"],
                tumor_volume=self.case_manager.masks.get("liver_tumor"))
        except Exception as error:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self._window, "Validation Failed", str(error))
            return False
        QApplication.restoreOverrideCursor()
        r["result"] = result
        self.viewer.view_3d.set_resection(result.retained, result.removed)
        self._show_validated(result)
        return True

    def _show_validated(self, result):
        tab = self.tab
        tab.set_validation_report(result.validation)
        tab.set_validated_state(True)
        self._plane_check.stop()
        tab.show_vessel_analysis(None, "Analysing the vessels and the tumour...")
        self._check_vessels(result.removed_mask, result)
        self._refresh_safety()
        if tab.part_checks["removed"].isChecked():
            self.viewer.set_extra_overlay("resection_removed", result.removed_mask)
        if not result.validation.passed:
            self.message.emit("Validation FAILED: " + " ".join(result.validation.messages))

    def _on_part_visibility(self, part, visible):
        """The 'Removed' checkbox also shows/hides the removed mask in the 2D views."""
        r = self.resection
        if part != "removed" or r is None or r["result"] is None:
            return
        mask = r["result"].removed_mask
        if mask is None and self._brush_active():
            mask = r["brush"].removed_mask
        if mask is not None:
            self.viewer.set_extra_overlay("resection_removed", mask if visible else None)

    def _toggle_plane_widget(self, enabled):
        view = self.viewer.view_3d
        if enabled and self.resection is not None:
            view.enable_plane_widget(self._on_plane_dragged)
        else:
            view.disable_plane_widget()

    def _on_plane_dragged(self, origin, normal):
        """3D widget released: express the plane in slider terms, then re-cut."""
        if self.resection is None:
            return
        tab = self.tab
        offset, tilt_u, tilt_v = controls_from_plane(
            tab.preset(), self.resection["center"], CutPlane.make(origin, normal),
            flip=tab.plane_controls()["flip"])
        tab.set_plane_controls(offset, tilt_u, tilt_v, emit=True)

    def save_resection(self):
        if self.resection is None or self.resection["result"] is None:
            return
        if not self.validate_resection():           # masks are always saved validated
            return
        if self.resection["check"] is not None:     # the report needs the vessel check
            self.resection["save_waiting"] = True
            self.tab.set_save_note("Saving as soon as the vessels are checked...")
            return
        self._write_resection()

    def _write_resection(self):
        try:
            liver_file = self.case_manager.get_mask_path("liver")
            reference = liver_file if liver_file.exists() else None
            out_dir = self.case_manager.get_results_directory() / "resection"
            extras = {}
            if self.tab.method() == "freehand" and self.resection["contour"] is not None:
                extras = dict(contour=contour_polydata(self.resection["contour"].points),
                              cutting_surface=self.resection["cut_surface"])
            written = export_resection(
                self.resection["result"], out_dir, self.resection.get("safety"),
                self.tab.condition(), extra_meshes=extras,
                reference_mask_path=reference)
        except Exception as error:
            self.tab.set_save_note("NOT saved.", True)
            QMessageBox.critical(self._window, "Unable to Save Resection", str(error))
            return
        check = ("masks verified against the original liver segmentation" if reference
                 else "masks written on the CT grid")
        self.tab.set_save_note(f"Saved to {out_dir}")
        self.message.emit(f"Resection saved to {out_dir} ({len(written)} files; {check}).")


def _analyse_vessels(case, result):
    """Vessel + tumour analysis of a validated cut. Runs in a background thread."""
    # Expert masks win even if only the TotalSegmentator ones were loaded.
    case.get_existing_masks([k for k in EXPERT_KEYS if k not in case.masks])
    report, roots = case.get_expert_import()
    vessels, flow = select_vessels(case.masks, report)
    analysis = analyze_vessels(result.removed_mask, result.remnant_mask, vessels,
                               case.masks.get("liver_tumor"), roots={"hepatic_vein": roots})
    analysis.update(flow)
    return analysis


def _json_safe(value):
    """numpy scalars / bools -> plain Python, recursively (for the JSON report)."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
