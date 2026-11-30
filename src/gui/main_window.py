"""Main application window for the Liver Digital Twin.

Patient/case state and output-path management are handled by CaseManager.

Medical-image visualization is handled by QuadViewer.

Segmentation computation is handled outside the GUI by SegmentationWorker;
WHAT can be segmented is defined in src/core/structures.py.
"""

from pathlib import Path

import vtk
from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QMainWindow,
                               QMessageBox, QScrollArea, QStatusBar, QTabWidget, QWidget)
from src.core.case_manager import CaseManager
# from src.core.structures import (STRUCTURE_BY_KEY, plan_runs, missing_runs, keys_for_groups)
from src.core.stuctures import (STRUCTURE_BY_KEY, plan_runs, missing_runs, keys_for_groups) 
from src.gui.tabs import data_tab, resection_tab, segmentation_tab
from src.gui.viewer.quad_viewer import QuadViewer
from src.io.dicom_io import load_dicom
from src.io.nifti_io import load_nifti
from src.segmentation_module.segmentation_runner import SegmentationWorker
from src.resection_module import (PRESETS, VESSEL_KEYS, BrushSession, CutPlane, ResectionResult,
                                  Stroke, VoxelVolumeCalculator, analyze_vessels, assess_remnant,
                                  controls_from_plane, densify_samples, export_resection,
                                  finalize_brush, finalize_plane_cut, plane_from_controls, resect)
from src.mesh_module.surface import build_surface
from src.resection_module.split import mesh_is_closed, mesh_volume_ml
from src.resection_module.freehand import (ExtrusionCut, SurfaceRayCaster, build_contour,
                                           contour_polydata, freehand_resect, validate_contour)

OFFSET_MARGIN_MM = 10.0        # plane may travel this far beyond the liver


class MainWindow(QMainWindow):
    """Main graphical interface for the Liver Digital Twin."""

    def __init__(self):
        """Initialize the application window and its components."""
        super().__init__()

        # Application components
        self.case_manager = CaseManager()

        # References are kept while segmentation is running.
        self.segmentation_thread = None
        self.segmentation_worker = None

        # Active virtual resection: liver surface, voxel calculator, last cut.
        self.resection = None

        self._configure_window()
        self._build_ui()

    # Window construction
    # =====================================================================
    def _configure_window(self):
        """Configure the main application window."""
        self.setWindowTitle("Liver Digital Twin")
        self.resize(1400, 900)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready - Load medical imaging data.")

    def _build_ui(self):
        """Build the main application interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # ------------------------------------------------------------
        # Left side: tabs
        # ------------------------------------------------------------
        self.tabs = QTabWidget()
        self.data_tab = data_tab.DataTab()
        self.segmentation_tab = segmentation_tab.SegmentationTab()
        self.resection_tab = resection_tab.ResectionTab()
        # Every tab scrolls vertically, so long tabs work on small screens.
        for tab, title in ((self.data_tab, "Data"),
                           (self.segmentation_tab, "Segmentation"),
                           (self.resection_tab, "Resection")):
            self.tabs.addTab(self._scrollable(tab), title)
        self.tabs.setMinimumWidth(
            max(self.tabs.widget(i).minimumWidth() for i in range(self.tabs.count())) + 8)

        # ------------------------------------------------------------
        # Right side: 2x2 quad viewer (axial / sagittal / coronal / 3D)
        # ------------------------------------------------------------
        self.viewer = QuadViewer()

        main_layout.addWidget(self.tabs, 0)
        main_layout.addWidget(self.viewer, 1)

        # Connect Data tab controls
        self.data_tab.load_nifti_button.clicked.connect(self.load_nifti_file)
        self.data_tab.load_dicom_button.clicked.connect(self.load_dicom_folder)
        self.data_tab.ww_control.valueChanged.connect(self.viewer_window_width_changed)
        self.data_tab.wl_control.valueChanged.connect(self.viewer_window_level_changed)

        # Connect Segmentation tab controls
        self.segmentation_tab.segment_button.clicked.connect(self.start_segmentation)
        self.segmentation_tab.visibility_changed.connect(self.viewer.set_mask_visible)
        for check in self.segmentation_tab.group_checks.values():
            check.toggled.connect(self._refresh_segment_button)
        self.segmentation_tab.force_check.toggled.connect(self._refresh_segment_button)

        # Connect Resection tab controls
        rt = self.resection_tab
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
        rt.brush_mode_changed.connect(lambda mode: self.viewer.view_3d.set_brush(mode=mode))
        rt.brush_size_changed.connect(lambda: self.viewer.view_3d.set_brush(
            radius=rt.brush_radius(), depth=rt.brush_depth()))
        rt.undo_requested.connect(self.brush_undo)
        rt.redo_requested.connect(self.brush_redo)
        rt.reset_requested.connect(self.brush_reset)
        # Keyboard: Ctrl+Z undo, Ctrl+Y / Ctrl+Shift+Z redo (brush strokes)
        for keys, slot in ((QKeySequence.Undo, self.brush_undo),
                           (QKeySequence("Ctrl+Y"), self.brush_redo),
                           (QKeySequence("Ctrl+Shift+Z"), self.brush_redo)):
            QShortcut(keys, self, activated=slot)
        rt.part_visibility_changed.connect(self._on_part_visibility)

    @staticmethod
    def _scrollable(widget):
        """Wrap a tab in a vertical scroll area (no horizontal scrolling)."""
        area = QScrollArea()
        area.setWidget(widget)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setMinimumWidth(widget.sizeHint().width()
                             + area.verticalScrollBar().sizeHint().width() + 4)
        return area

    def _show_tab(self, widget):
        for i in range(self.tabs.count()):
            area = self.tabs.widget(i)
            if area is widget or getattr(area, "widget", lambda: None)() is widget:
                self.tabs.setCurrentIndex(i)
                return

    def closeEvent(self, event):
        """Release the VTK render window cleanly.

        Qt only sends closeEvent to the top-level window, so child widgets
        (like the 3D viewer) must be shut down from here.
        """
        self.viewer.shutdown()
        super().closeEvent(event)

    # NIfTI loading
    # =====================================================================
    def load_nifti_file(self):
        """Open a file dialog and load a NIfTI CT volume."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select NIfTI Volume", "", "NIfTI Files (*.nii *.nii.gz)"
        )

        # The user pressed Cancel.
        if not file_path:
            return

        try:
            self.statusBar().showMessage("Loading NIfTI volume...")
            volume = load_nifti(file_path)

            # CaseManager owns the case information.
            self.case_manager.set_nifti_case(file_path, volume)
            self._display_loaded_volume(volume)

            source_path = Path(file_path)
            self.data_tab.file_label.setText(f"NIfTI\n{source_path.name}")
            self.statusBar().showMessage("NIfTI volume loaded successfully.")

            self._refresh_segment_button()

        except Exception as error:
            QMessageBox.critical(self, "Unable to Load NIfTI", str(error))
            self.statusBar().showMessage("Failed to load NIfTI volume.")

    # DICOM loading
    # =====================================================================
    def load_dicom_folder(self):
        """Open a folder-selection dialog and load a DICOM series."""
        folder_path = QFileDialog.getExistingDirectory(
            self, "Select DICOM Folder", ""
        )

        # The user pressed Cancel.
        if not folder_path:
            return

        try:
            self.statusBar().showMessage("Loading DICOM series...")
            volume = load_dicom(folder_path)

            # CaseManager stores the DICOM source and resulting volume.
            self.case_manager.set_dicom_case(folder_path, volume)
            self._display_loaded_volume(volume)

            source_path = Path(folder_path)
            self.data_tab.file_label.setText(f"DICOM\n{source_path.name}")
            self.statusBar().showMessage("DICOM series loaded successfully.")

            self._refresh_segment_button()

        except Exception as error:
            QMessageBox.critical(self, "Unable to Load DICOM", str(error))
            self.statusBar().showMessage("Failed to load DICOM series.")

    # Volume display
    # =====================================================================
    def _display_loaded_volume(self, volume):
        """Display a newly loaded CT and configure its viewer controls."""
        self.end_resection()                        # the cut belonged to the old CT
        self.viewer.set_volume(volume)
        self.segmentation_tab.reset_results()       # masks belonged to the old CT
        self._refresh_resection_availability()
        self._configure_controls_for_volume()

        # Push study/series description to each 2D pane's corner overlay.
        self.viewer.set_overlay_text(self._build_overlay_text(volume))

    def _build_overlay_text(self, volume):
        """
        Build a short overlay string from a MedicalVolume's DICOM metadata.

        Returns an empty string when no metadata is available (e.g. NIfTI).
        """
        meta = getattr(volume, "metadata", None) or {}
        study = (meta.get("StudyDescription") or "").strip()
        series = (meta.get("SeriesDescription") or "").strip()
        parts = [p for p in (study, series) if p]
        return " ".join(parts)

    def _configure_controls_for_volume(self):
        """Configure slice and viewing controls for the current CT."""
        ct_volume = self.case_manager.ct_volume
        if ct_volume is None:
            return
      
        self.data_tab.ww_control.setEnabled(True)
        self.data_tab.wl_control.setEnabled(True)
        self.segmentation_tab.segment_button.setEnabled(True)


    # Saved segmentations (loaded only when the user asks)
    # =====================================================================
    def _refresh_segment_button(self, *_):
        """Make the button and the info line say what a click will do.

        Nothing is loaded here - only file names on disk are checked.
        """
        tab = self.segmentation_tab
        if self.case_manager.ct_volume is None:
            tab.segment_button.setText("Run Segmentation")
            tab.set_saved_info("")
            return

        try:
            case_dir = self.case_manager.get_results_directory()
            runs = plan_runs(tab.selected_groups())
            pending = missing_runs(runs, case_dir)
            saved = [
                STRUCTURE_BY_KEY[k].label for k in self.case_manager.existing_mask_keys()
            ]
        except Exception as error:
            tab.set_saved_info(f"Could not check saved results: {error}")
            return

        if tab.force_rerun():
            tab.segment_button.setText("Re-run Segmentation")
        elif not pending:
            tab.segment_button.setText("Load Saved Segmentation")
        else:
            tab.segment_button.setText("Run Segmentation")

        if saved:
            tab.set_saved_info(f"Saved results found: {', '.join(saved)}.")
        else:
            tab.set_saved_info("No saved results for this volume yet.")

    def _load_masks_from_disk(self, keys):
        """Load saved masks for `keys` and display them. No model is run."""
        try:
            found = self.case_manager.get_existing_masks(keys)
        except Exception as error:
            QMessageBox.critical(self, "Unable to Load Segmentation", str(error))
            return

        if not found:
            self.statusBar().showMessage("No saved segmentation could be loaded.")
            return

        empty_labels = self._show_masks()
        message = f"Loaded {len(found)} saved structure(s) - nothing was recomputed."
        if empty_labels:
            message += " Nothing found for: " + ", ".join(empty_labels) + "."
        self.statusBar().showMessage(message)

    def _show_masks(self):
        """Push the CaseManager's masks to the viewer and the display checkboxes.

        Returns the labels of structures whose mask is empty ('none found').
        """
        masks = dict(self.case_manager.masks)
        empty = {k for k, m in masks.items() if not m.voxel_data.any()}

        # The tab first (it decides default visibility), then the viewer.
        self.segmentation_tab.set_available(set(masks), empty)
        self.end_resection()                        # meshes are rebuilt from the new masks
        self.viewer.set_masks(masks, self.segmentation_tab.visible_keys())
        self._refresh_resection_availability()
        return [STRUCTURE_BY_KEY[k].label for k in sorted(empty)]


    # CT Window Width / Window Level
    # =====================================================================
    def viewer_window_width_changed(self, value):
        """Apply the selected Window Width to the viewer."""
        self.viewer.set_window_width(value)

    def viewer_window_level_changed(self, value):
        """Apply the selected Window Level to the viewer."""
        self.viewer.set_window_level(value)

    # Segmentation
    # =====================================================================
    def start_segmentation(self):
        """
        Segment the structures ticked in the Segmentation tab.

        plan_runs() turns the ticked groups into the minimal list of
        TotalSegmentator runs. Only runs whose results are not on disk yet
        are executed. If everything already exists, the saved masks are
        simply loaded - nothing is recomputed unless the user ticks
        "Recompute even if results already exist".
        SegmentationWorker executes the runs outside the GUI thread.
        """
        if self.case_manager.ct_volume is None:
            return

        try:
            runs = plan_runs(self.segmentation_tab.selected_groups())
            case_dir = self.case_manager.get_results_directory()
        except Exception as error:
            QMessageBox.critical(self, "Segmentation Preparation Failed", str(error))
            return

        if self.segmentation_tab.force_rerun():
            runs_to_execute = runs                    # user asked to recompute
        else:
            runs_to_execute = missing_runs(runs, case_dir)

        if not runs_to_execute:
            # Everything selected already exists: just show it.
            self._load_masks_from_disk(keys_for_groups(self.segmentation_tab.selected_groups()))
            return

        try:
            self.statusBar().showMessage("Preparing segmentation input...")
            input_path = self.case_manager.prepare_segmentation_input()
        except Exception as error:
            QMessageBox.critical(self, "Segmentation Preparation Failed", str(error))
            return

        self._set_processing_state(True)
        self.segmentation_tab.set_progress(0, len(runs_to_execute), "Starting...")
        self.statusBar().showMessage("Running segmentation...")

        self.segmentation_thread = QThread()
        self.segmentation_worker = SegmentationWorker(
            input_path=input_path,
            output_dir=case_dir,
            runs=runs_to_execute,
        )

        # Run the worker outside the main GUI thread.
        self.segmentation_worker.moveToThread(self.segmentation_thread)

        self.segmentation_thread.started.connect(self.segmentation_worker.run)
        self.segmentation_worker.progress.connect(self.segmentation_progress)
        self.segmentation_worker.finished.connect(self.segmentation_finished)
        self.segmentation_worker.failed.connect(self.segmentation_failed)

        self.segmentation_worker.finished.connect(self.segmentation_thread.quit)
        self.segmentation_worker.failed.connect(self.segmentation_thread.quit)

        self.segmentation_thread.finished.connect(self.segmentation_worker.deleteLater)
        self.segmentation_thread.finished.connect(self.segmentation_thread.deleteLater)

        self.segmentation_thread.start()

    def segmentation_progress(self, step, total, message):
        """Show which model is currently running."""
        self.segmentation_tab.set_progress(step, total, message)
        self.statusBar().showMessage(message)

    def segmentation_finished(self, results):
        """Load and display newly generated segmentations.

        results : dict {structure key: mask file path}
        """
        try:
            # Load the new files AND any already-saved ones the user ticked
            # (e.g. a liver computed earlier), straight from disk.
            keys = set(results) | set(
                keys_for_groups(self.segmentation_tab.selected_groups())
            )
            self.case_manager.get_existing_masks(keys)

            empty_labels = self._show_masks()

            message = "Segmentation completed."
            if empty_labels:
                message += " Nothing found for: " + ", ".join(empty_labels) + "."
            self.statusBar().showMessage(message)

        except Exception as error:
            QMessageBox.critical(self, "Unable to Display Segmentation", str(error))
            self.statusBar().showMessage(
                "Segmentation completed but the masks could not be displayed."
            )
        finally:
            self._set_processing_state(False)

    def segmentation_failed(self, error_message):
        """Display an error; keep whatever finished before the failure."""
        # The worker sends "summary\n\nfull traceback": show the summary,
        # keep the traceback behind the "Show Details..." button.
        summary, _, details = error_message.partition("\n\n")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Segmentation Failed")
        box.setText(summary)
        if details:
            box.setDetailedText(details)
        box.exec()
        self.statusBar().showMessage("Segmentation failed.")
        self._set_processing_state(False)

        # Runs that completed before the failure are already saved; clicking
        # the button again continues with only the missing ones.
        self.statusBar().showMessage(
            "Segmentation failed. Finished parts were saved - click again to continue."
        )

    def _set_processing_state(self, processing):
        """Enable or disable controls while segmentation is running."""
        has_volume = self.case_manager.ct_volume is not None

        self.data_tab.load_nifti_button.setEnabled(not processing)
        self.data_tab.load_dicom_button.setEnabled(not processing)
        self.data_tab.ww_control.setEnabled(has_volume and not processing)
        self.data_tab.wl_control.setEnabled(has_volume and not processing)
        self.segmentation_tab.segment_button.setEnabled(has_volume and not processing)
        self.segmentation_tab.set_processing(processing)

        if not processing:
            self.segmentation_tab.hide_progress()
            self._refresh_segment_button()

    # Virtual resection
    # =====================================================================
    def _refresh_resection_availability(self):
        liver = self.case_manager.masks.get("liver")
        available = liver is not None and bool(liver.voxel_data.any())
        if self.resection is None:
            self.resection_tab.set_available(available)

    def start_resection(self):
        """Cut the liver surface with the plane from the Resection tab."""
        liver = self.case_manager.masks.get("liver")
        if liver is None or not liver.voxel_data.any():
            QMessageBox.information(self, "Resection", "No liver segmentation is loaded.")
            return
        try:
            self.statusBar().showMessage("Preparing the liver surface for resection...")
            surface = self.viewer.view_3d.get_mesh("liver")
            if surface is None or surface.n_points == 0:
                raise RuntimeError("The liver surface could not be built.")
            # Volumes always come from the ORIGINAL segmentation (never from
            # the smoothed mesh), minus tumour voxels when a tumour mask is loaded.
            voxels = VoxelVolumeCalculator(liver, self.case_manager.masks.get("liver_tumor"))
        except Exception as error:
            QMessageBox.critical(self, "Unable to Start Resection", str(error))
            self.statusBar().showMessage("Resection could not be started.")
            return

        b = surface.bounds
        size = 1.3 * max(b[1] - b[0], b[3] - b[2], b[5] - b[4])
        pad = 0.15 * size
        self.resection = dict(
            surface=surface, voxels=voxels, center=voxels.center, result=None,
            liver_mask=liver,                 # ORIGINAL segmentation, CT grid
            caster=None, contour=None, contour_report=None, cut_surface=None,
            brush=None,
            plane_size=size,
            widget_bounds=(b[0] - pad, b[1] + pad, b[2] - pad, b[3] + pad, b[4] - pad, b[5] + pad),
        )
        tab = self.resection_tab
        tab.set_active(True)
        tab.set_available(True, "Resecting the liver. Move the plane; the normal "
                                "points to the part that is removed.")
        self._update_offset_range()
        tab.reset_plane()
        self._on_resection_method_changed(tab.method())
        self._show_tab(tab)

    def end_resection(self):
        """Forget the current cut and show the whole liver again."""
        if self.resection is None:
            return
        self.resection = None
        self.viewer.set_extra_overlay("resection_removed", None)
        self.viewer.view_3d.clear_resection()
        self.resection_tab.set_active(False)
        self.resection_tab.set_available(
            self.case_manager.masks.get("liver") is not None)

    def _update_offset_range(self, *_):
        if self.resection is None:
            return
        normal = PRESETS[self.resection_tab.preset()]["normal"]
        lo, hi = self.resection["voxels"].extent_along(normal)
        self.resection_tab.set_offset_range(lo - OFFSET_MARGIN_MM, hi + OFFSET_MARGIN_MM)

    def _current_plane(self):
        controls = self.resection_tab.plane_controls()
        return plane_from_controls(center=self.resection["center"], **controls)

    def _apply_resection_plane(self):
        if self.resection is None or self.resection_tab.method() != "plane":
            return
        try:
            plane = self._current_plane()
            result = resect(self.resection["surface"], plane, self.resection["voxels"])
        except Exception as error:
            self.statusBar().showMessage(f"Cut failed: {error}")
            return
        self.resection["result"] = result          # preview until validated
        self.viewer.set_extra_overlay("resection_removed", None)
        self.resection_tab.set_validated_state(False)

        view = self.viewer.view_3d
        view.set_cut_plane(plane.origin, plane.normal, self.resection["plane_size"],
                           self.resection["widget_bounds"])
        view.set_resection(result.retained, result.removed)
        self._refresh_safety()

    def _refresh_safety(self, *_):
        if self.resection is None or self.resection["result"] is None:
            return
        result = self.resection["result"]
        safety = assess_remnant(result.remnant_fraction,
                                self.resection_tab.threshold_percent())
        self.resection["safety"] = safety
        self.resection_tab.show_result(result, safety)
        self.statusBar().showMessage(
            f"Remnant {result.retained_ml:.0f} mL ({100 * result.remnant_fraction:.1f} %) - "
            f"{safety.level.upper()}")

    # ---- method switch ----------------------------------------------------
    def _on_resection_method_changed(self, method):
        if self.resection is None:
            return
        view = self.viewer.view_3d
        self.resection["result"] = None
        self.resection_tab.clear_results()
        view.stop_brush()
        if method == "plane":
            view.stop_freehand()
            view.show_contour(None)
            view.show_cut_surface(None)
            self._apply_resection_plane()
        elif method == "brush":
            self.resection_tab.widget_check.setChecked(False)
            view.disable_plane_widget()
            view.clear_cut_plane()
            view.stop_freehand()
            view.show_contour(None)
            view.show_cut_surface(None)
            if self.resection["brush"] is None:
                try:
                    self.resection["brush"] = BrushSession(self.resection["liver_mask"],
                                                           self.case_manager.ct_volume)
                except Exception as error:
                    QMessageBox.critical(self, "Brush Unavailable", str(error))
                    self.resection_tab.method_combo.setCurrentIndex(0)
                    return
            self._brush_refresh()               # earlier strokes are kept
        else:
            self.resection_tab.widget_check.setChecked(False)   # widget also uses left-drag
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
        self.resection_tab.clear_results()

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
            self.statusBar().showMessage("Drawing: trace a closed loop on the liver with the left button.")
        else:
            view.stop_freehand()

    def _on_stroke_finished(self, raw_points, direction):
        """Mouse released: build and validate the closed contour."""
        caster = self._freehand_caster()
        contour = build_contour(raw_points, direction, caster)
        report = validate_contour(contour, caster)
        self.resection.update(contour=contour, contour_report=report)
        self.viewer.view_3d.show_contour(contour.points, contour.direction, report.passed)
        self.resection_tab.set_contour_report(report)
        self.statusBar().showMessage(
            "Contour valid - click 'Cut along contour'." if report.passed
            else "Contour not valid: " + " ".join(report.messages))

    def _clear_contour(self):
        if self.resection is None:
            return
        self.resection.update(contour=None, contour_report=None, cut_surface=None)
        self.viewer.view_3d.show_contour(None)
        self._show_uncut_liver()
        self.resection_tab.set_contour_report(None)

    def apply_freehand_cut(self):
        r = self.resection
        if r is None or r["contour"] is None or not r["contour_report"].passed:
            return
        self.resection_tab.set_drawing(False)          # give the mouse back to the camera
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.statusBar().showMessage("Cutting along the contour...")
        try:
            cut = ExtrusionCut(r["contour"], self.resection_tab.freehand_depth())
            result, cut_surface, report = freehand_resect(
                r["surface"], r["liver_mask"], cut, self._freehand_caster(),
                ct_volume=self.case_manager.ct_volume,
                tumor_volume=self.case_manager.masks.get("liver_tumor"))
        except Exception as error:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Freehand Cut Failed", str(error))
            return
        QApplication.restoreOverrideCursor()

        r.update(result=result, cut_surface=cut_surface)
        view = self.viewer.view_3d
        view.set_resection(result.retained, result.removed)
        view.show_cut_surface(cut_surface)
        self.resection_tab.set_contour_report(r["contour_report"])
        self._show_validated(result)
        if not report.passed:
            self.statusBar().showMessage("Cut done, but validation FAILED: " + " ".join(report.messages))

    # ---- brush ------------------------------------------------------------
    def _toggle_brush(self, enabled):
        if self.resection is None or self.resection["brush"] is None:
            return
        view, tab = self.viewer.view_3d, self.resection_tab
        if enabled:
            view.start_brush(tab.brush_radius(), tab.brush_depth(), tab.brush_mode(),
                             on_stroke=self._on_brush_stroke,
                             on_radius=lambda r: tab.set_brush_size(radius=r),
                             on_depth=lambda d: tab.set_brush_size(depth=d))
        else:
            view.stop_brush()

    def _on_brush_stroke(self, points, directions):
        session, tab = self.resection["brush"], self.resection_tab
        pts, dirs = densify_samples(points, directions, tab.brush_radius())
        stroke = Stroke(tab.brush_mode(), pts, dirs, tab.brush_radius(), tab.brush_depth())
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            changed = session.apply(stroke)
            self._brush_refresh()
        finally:
            QApplication.restoreOverrideCursor()
        verb = "removed" if stroke.mode == "cut" else "restored"
        self.statusBar().showMessage(f"Stroke {len(session.history)}: {changed * session.voxel_ml:.1f} mL {verb}.")

    def _brush_refresh(self):
        """Re-mesh both parts from the brush masks and update the volumes (preview)."""
        r = self.resection
        session, view, tab = r["brush"], self.viewer.view_3d, self.resection_tab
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
            retained_closed=mesh_is_closed(retained) if retained.GetNumberOfCells() else True,
            removed_closed=mesh_is_closed(removed) if removed.GetNumberOfCells() else True,
            total_ml=vol["total_ml"], retained_ml=vol["retained_ml"], removed_ml=vol["removed_ml"],
            tumor_excluded=vol["tumor_excluded"], tumor_ml=vol["tumor_ml"],
            extra=dict(method="brush"))
        tab.set_history(len(session.history), len(session.redo_stack), vol["removed_ml"])
        self._refresh_safety()
        tab.set_validated_state(False, can_validate=bool(session.removed.any()))
        tab.show_vessel_analysis(None)

    def _brush_active(self):
        return (self.resection is not None and self.resection["brush"] is not None
                and self.resection_tab.method() == "brush")

    def brush_undo(self):
        if self._brush_active() and self.resection["brush"].undo():
            self._brush_refresh()
            self.statusBar().showMessage("Undo.")

    def brush_redo(self):
        if self._brush_active() and self.resection["brush"].redo():
            self._brush_refresh()
            self.statusBar().showMessage("Redo.")

    def brush_reset(self):
        if not self._brush_active():
            return
        if QMessageBox.question(self, "Reset brush",
                                "Discard all brush strokes and return to the original liver?"
                                ) != QMessageBox.Yes:
            return
        self.resection["brush"].reset()
        self._brush_refresh()
        self.statusBar().showMessage("Brush reset - original liver restored.")

    # ---- validation + masks ------------------------------------------------
    def validate_resection(self):
        """Split + validate the current cut and rasterise it onto the original mask."""
        r = self.resection
        if r is None:
            return False
        if r["result"] is not None and r["result"].validated:
            return True
        if self.resection_tab.method() == "freehand":
            self.apply_freehand_cut()
            return r["result"] is not None and r["result"].validated
        if self.resection_tab.method() == "brush":
            if r["brush"] is None or not r["brush"].removed.any():
                return False
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.statusBar().showMessage("Validating the brush resection...")
            try:
                result = finalize_brush(r["brush"], r["surface"], r["liver_mask"],
                                        self.case_manager.masks.get("liver_tumor"))
            except Exception as error:
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Validation Failed", str(error))
                return False
            QApplication.restoreOverrideCursor()
            r["result"] = result
            self.viewer.view_3d.set_resection(result.retained, result.removed)
            self._show_validated(result)
            return True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.statusBar().showMessage("Validating the cut and creating masks...")
        try:
            result = finalize_plane_cut(
                r["surface"], r["liver_mask"], self.case_manager.ct_volume,
                self._current_plane(), preview=r["result"],
                tumor_volume=self.case_manager.masks.get("liver_tumor"))
        except Exception as error:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Validation Failed", str(error))
            return False
        QApplication.restoreOverrideCursor()
        r["result"] = result
        self.viewer.view_3d.set_resection(result.retained, result.removed)
        self._show_validated(result)
        return True

    def _show_validated(self, result):
        tab = self.resection_tab
        tab.set_validation_report(result.validation)
        tab.set_validated_state(True)
        self._refresh_safety()
        self._analyse_vessels(result)
        if tab.part_checks["removed"].isChecked():
            self.viewer.set_extra_overlay("resection_removed", result.removed_mask)
        if not result.validation.passed:
            self.statusBar().showMessage("Validation FAILED: " + " ".join(result.validation.messages))

    def _analyse_vessels(self, result):
        """Vessel + tumour analysis of a validated cut (stored in the saved report)."""
        masks = self.case_manager.masks
        vessels = {k: masks[k] for k in VESSEL_KEYS if k in masks}
        try:
            analysis = analyze_vessels(result.removed_mask, result.remnant_mask, vessels,
                                       masks.get("liver_tumor"))
        except Exception as error:
            self.resection_tab.show_vessel_analysis(None, f"Vessel analysis failed: {error}")
            return
        result.extra["vascular_analysis"] = _json_safe(analysis)
        self.resection_tab.show_vessel_analysis(analysis)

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
        tab = self.resection_tab
        offset, tilt_u, tilt_v = controls_from_plane(
            tab.preset(), self.resection["center"], CutPlane.make(origin, normal),
            flip=tab.plane_controls()["flip"])
        tab.set_plane_controls(offset, tilt_u, tilt_v, emit=True)

    def save_resection(self):
        if self.resection is None or self.resection["result"] is None:
            return
        if not self.validate_resection():           # masks are always saved validated
            return
        try:
            liver_file = self.case_manager.get_mask_path("liver")
            reference = liver_file if liver_file.exists() else None
            out_dir = self.case_manager.get_results_directory() / "resection"
            extras = {}
            if self.resection_tab.method() == "freehand" and self.resection["contour"] is not None:
                extras = dict(contour=contour_polydata(self.resection["contour"].points),
                              cutting_surface=self.resection["cut_surface"])
            written = export_resection(
                self.resection["result"], out_dir, self.resection.get("safety"),
                self.resection_tab.condition(), extra_meshes=extras,
                reference_mask_path=reference)
        except Exception as error:
            QMessageBox.critical(self, "Unable to Save Resection", str(error))
            return
        check = ("masks verified against the original liver segmentation" if reference
                 else "masks written on the CT grid")
        self.statusBar().showMessage(f"Resection saved to {out_dir} ({len(written)} files; {check}).")


def _json_safe(value):
    """numpy scalars / bools -> plain Python, recursively (for the JSON report)."""
    import numpy as np
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
