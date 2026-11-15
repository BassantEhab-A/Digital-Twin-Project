"""Main application window for the Liver Digital Twin.

Patient/case state and output-path management are handled by CaseManager.

Medical-image visualization is handled by QuadViewer.

Segmentation computation is handled outside the GUI by SegmentationWorker;
WHAT can be segmented is defined in src/core/structures.py.

Resection planning is handled by ResectionEngine (the maths) and ResectionWorker
(the thread); the Resection tab only reports what the user asked for.
"""

from pathlib import Path

from PySide6.QtCore import QThread, QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QStatusBar,
    QTabWidget,
    QWidget,
)
from src.core.case_manager import CaseManager
# from src.core.structures import (STRUCTURE_BY_KEY, plan_runs, missing_runs, keys_for_groups)
from src.core.stuctures import (STRUCTURE_BY_KEY, plan_runs, missing_runs, keys_for_groups) 
from src.gui.tabs import data_tab, segmentation_tab, resection_tab
from src.gui.viewer.cut_surface import build_cut_surface
from src.gui.viewer.quad_viewer import QuadViewer
from src.io.dicom_io import load_dicom
from src.io.nifti_io import load_nifti
from src.resection_module.resection_engine import ResectionEngine
from src.resection_module.resection_report import build_report, write_report
from src.resection_module.resection_runner import ResectionWorker
from src.segmentation_module.segmentation_runner import SegmentationWorker


def plan_to_export(preview, engine):
    """Which plan the Export button writes down: the preview, else the accepted one.

    Confirming hands the panel the accepted plan and drops the preview, so a
    button that only knew about previews would go quiet exactly when the plan is
    worth keeping. Nothing on screen and nothing accepted is nothing to write.
    """
    if preview is not None:
        return preview
    return None if engine is None else engine.accepted_state()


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

        # Resection: the engine owns this case's masks, the worker computes previews.
        self.resection_engine = None
        self.resection_thread = None
        self.resection_worker = None
        self.resection_preview = None
        self._preview_pending = False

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
        # Left side: tabs, each panel in a scroll area of its own
        # ------------------------------------------------------------
        self.tabs = QTabWidget()
        self.data_tab = data_tab.DataTab()
        self.segmentation_tab = segmentation_tab.SegmentationTab()
        self.resection_tab = resection_tab.ResectionTab()
        for page, label in ((self.data_tab, "Data"),
                            (self.segmentation_tab, "Segmentation"),
                            (self.resection_tab, "Resection")):
            self.tabs.addTab(self._scrollable(page), label)
        self._resection_page = self.tabs.count() - 1
        self.tabs.currentChanged.connect(self._on_tab_changed)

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
        self.resection_tab.cut_changed.connect(self.show_cutting_surface)
        self.resection_tab.preview_requested.connect(self.preview_resection)
        self.resection_tab.confirm_requested.connect(self.confirm_resection)
        self.resection_tab.cancel_requested.connect(self.cancel_resection)
        self.resection_tab.centre_requested.connect(self._centre_plane_on_crosshair)
        self.resection_tab.export_requested.connect(self.export_resection_plan)
        self.resection_tab.undo_requested.connect(self._undo_last_operation)
        self.resection_tab.redo_requested.connect(self._redo_last_operation)
        self.resection_tab.reset_requested.connect(self.reset_resection_plan)
        self.resection_tab.region_visibility_changed.connect(
            self.viewer.set_resection_visible)

        # Planning with the mouse in the 3D view (plan §7's interactive goal).
        self.viewer.set_cut_source(self.resection_tab.current_cut)
        self.viewer.plane_dragged.connect(self._plane_is_being_dragged)
        self.viewer.plane_placed.connect(self._plane_was_placed)
        self.viewer.trace_finished.connect(self._island_was_traced)

    @staticmethod
    def _scrollable(page: QWidget) -> QScrollArea:
        """Put one tab's panel in a scroll area, without moving the 2x2 grid.

        A panel taller than the window asked the window to grow, and a panel that
        still did not fit lost its bottom half - either way the quad viewer was
        being sized by how many controls a panel happened to have. Scrolling
        takes the height question away.

        The width is the part that cannot be given up: the grid keeps exactly the
        room the panels left it today, so the scroll bar's own gutter is paid for
        inside the column instead. The widest panel therefore sits a few pixels
        wider than its viewport and can be nudged sideways; nothing is clipped,
        because the area still hands the panel the width it asked for.
        """
        area = QScrollArea()
        area.setWidget(page)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)      # the tab widget already draws one
        area.setMinimumWidth(page.sizeHint().width())
        return area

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
        self.viewer.set_volume(volume)
        self.segmentation_tab.reset_results()       # masks belonged to the old CT
        self._reset_resection()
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
        self.viewer.set_masks(masks, self.segmentation_tab.visible_keys())
        self._refresh_resection_engine()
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

    # Resection planning
    # =====================================================================
    def _refresh_resection_engine(self):
        """Hand the Resection tab the masks this case now has.

        A plan is a statement about specific masks, so a new segmentation
        drops the preview instead of leaving a cut drawn through anatomy that
        is no longer on screen.
        """
        self._reset_resection()
        if self.case_manager.ct_volume is None:
            return

        try:
            self.resection_engine = ResectionEngine(
                self.case_manager.ct_volume, self.case_manager.masks)
        except Exception as error:
            self.statusBar().showMessage(f"Resection unavailable: {error}")
            return

        self.resection_tab.set_case(self.resection_engine)
        # Whether the plane and the mouse tools appear is the tab's and the
        # scene's question to answer, and the answer is usually no: a
        # segmentation has just finished, and the user is still on that tab.
        self._on_tab_changed(self.tabs.currentIndex())

    def _reset_resection(self):
        self.resection_engine = None
        self.resection_preview = None
        self.resection_tab.set_case(None)
        self.viewer.set_cut_tools_available(False)
        self.viewer.clear_resection()

    def show_cutting_surface(self, cut):
        """Draw the surface the controls describe - cheap, so it can track a drag.

        A moved surface means different voxels, so a preview of the old one is
        no longer about this plan: both halves leave the scene with it (plan §9).
        """
        self.viewer.set_method(self.resection_tab.method_combo.currentData())
        self.viewer.clear_resection()
        self.resection_preview = None
        self.resection_tab.reset_plan()
        self._draw_cut_surface(cut)

    def _draw_cut_surface(self, cut) -> None:
        """Put the surface in the scene, if this is the tab and the moment for it."""
        self.viewer.show_cut_surface(
            self._surface_mesh(cut) if self._planning_shown() else None)
        # The armed widget is the plane's picture while the Flat Plane method is
        # live, so a slider that moved the cut has to move the widget too, or
        # the scene would show two different planes at once.
        if cut is not None and hasattr(cut, "frame"):
            self.viewer.move_plane_widget(*cut.frame())

    def _planning_shown(self) -> bool:
        """Whether the cutting plane belongs in the scene right now.

        Three conditions, all of them the user's: this case has a liver to cut,
        the Resection tab is the one being read, and a surface has actually been
        chosen (§2A). A loaded CT and a finished segmentation are not a
        resection, so until all three hold there is no plane across the organ -
        and nothing else leaves the scene when this answer is no.
        """
        return (self.resection_engine is not None
                and self.tabs.currentIndex() == self._resection_page
                and self.resection_tab.method_selected)

    def _on_tab_changed(self, _index: int) -> None:
        """Leave the tab: the plane and its handles go. Enter it: they come back.

        They come back on the cut that is current, which is why the answer is
        drawn from the tab rather than remembered from the last emission: a
        segmentation left behind, a preview left behind and an accepted plan
        left behind all stay exactly as they were in the scene.
        """
        planning = (self.resection_engine is not None
                    and self.tabs.currentIndex() == self._resection_page)
        self.viewer.set_cut_tools_available(planning)
        self.viewer.set_method(self.resection_tab.method_combo.currentData())
        if self._planning_shown():
            self._draw_cut_surface(self.resection_tab.current_cut())
        else:
            self.viewer.show_cut_surface(None)

    def _surface_mesh(self, cut):
        """The picture of `cut`: the liver neighbourhood bounds how far it is drawn."""
        if self.resection_engine is None:
            return None
        return build_cut_surface(cut, self.resection_engine.ct_volume,
                                 self.resection_engine.liver_mask.voxel_data)

    def _centre_plane_on_crosshair(self):
        self.resection_tab.set_centre(self.viewer.crosshair_mm())

    # -------------------------------------------------- placed with the mouse
    def _plane_is_being_dragged(self, plane):
        """While the mouse is down the widget is the picture; the maths waits.

        Splitting the liver is a marching-cubes job, not a per-pixel one, so the
        halves catch up on the release. The plane itself never lies: the widget
        and the voxel classification read the same origin and normal.
        """
        point, normal = plane
        self.resection_tab.place_plane(point, normal, announce=False)

    def _plane_was_placed(self, plane):
        point, normal = plane
        self.resection_tab.place_plane(point, normal)
        self.preview_resection()

    def _island_was_traced(self, trace):
        points, normal = trace
        if self.resection_tab.place_island(points, normal):
            self.preview_resection()

    def preview_resection(self):
        """Split the liver by the current surface, outside the GUI thread."""
        if self.resection_tab.processing:
            # Letting go of a dragged plane can land while the previous preview
            # is still running. Dropping the request would leave the numbers of
            # a plane that is no longer on screen, so it runs when the thread
            # is free.
            self._preview_pending = True
            return
        cut = self.resection_tab.current_cut()
        if cut is None or self.resection_engine is None:
            return
        self._preview_pending = False
        self._start_resection_worker(cut, self.resection_tab.current_margin_mm)

    def _recheck_pending_preview(self) -> None:
        """Run the preview a mouse release asked for while the thread was busy.

        Deferred an event-loop turn, so the worker that just finished is fully
        retired before a new one is built on the same attributes.
        """
        if self._preview_pending:
            QTimer.singleShot(0, self.preview_resection)

    def _start_resection_worker(self, cut, margin_mm):
        self.resection_tab.set_processing(True)
        self.statusBar().showMessage("Computing resection...")

        self.resection_thread = QThread()
        self.resection_worker = ResectionWorker(self.resection_engine, cut,
                                                margin_mm=margin_mm)

        self.resection_worker.moveToThread(self.resection_thread)

        self.resection_thread.started.connect(self.resection_worker.run)
        self.resection_worker.progress.connect(self._resection_progress)
        self.resection_worker.finished.connect(self._resection_finished)
        self.resection_worker.failed.connect(self._resection_failed)

        self.resection_worker.finished.connect(self.resection_thread.quit)
        self.resection_worker.failed.connect(self.resection_thread.quit)

        self.resection_thread.finished.connect(self.resection_worker.deleteLater)
        self.resection_thread.finished.connect(self.resection_thread.deleteLater)

        self.resection_thread.start()

    def _resection_progress(self, step, total, message):
        self.statusBar().showMessage(message)

    def _resection_finished(self, result):
        """Show the two halves; the user still has to confirm them."""
        self.resection_preview = result
        self.resection_tab.show_preview(result)
        self.viewer.show_resection(
            result.resected, result.remaining, self.resection_tab.visible_regions(),
            margin_band=result.margin_band, cut=result.cut,
            margin_mm=result.measurements.get("safety_margin_mm", 0.0))

        # The method the user is looking at is named, so a cut the scissors
        # traced cannot be mistaken for a different kind of resection than the
        # one it became.
        self.statusBar().showMessage(
            result.warnings[0] if result.warnings
            else f"{result.cut_label} preview ready.")
        self._recheck_pending_preview()

    def _resection_failed(self, error_message):
        summary, _, details = error_message.partition("\n\n")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Resection Failed")
        box.setText(summary)
        if details:
            box.setDetailedText(details)
        box.exec()

        self.resection_tab.set_processing(False)
        self.resection_tab.set_error(summary)
        self.statusBar().showMessage("Resection failed.")

    def export_resection_plan(self):
        """Write the plan on screen, its numbers and its masks to the case folder.

        Everything lands in one overwritten `resection` directory inside the
        case's results: a plan someone cannot find again is a plan that gets
        re-run from memory.
        """
        result = plan_to_export(self.resection_preview, self.resection_engine)
        if result is None:
            return

        try:
            directory = self.case_manager.get_results_directory() / "resection"
            written = write_report(directory,
                                   build_report(result, self.resection_engine),
                                   result)
        except Exception as error:
            QMessageBox.critical(self, "Unable to Export Plan", str(error))
            self.statusBar().showMessage("Plan export failed.")
            return

        self.statusBar().showMessage(
            f"Plan exported to {directory} - {len(written)} files.")

    def confirm_resection(self):
        """Commit the previewed plan; the original masks stay untouched."""
        if self.resection_engine is None or self.resection_preview is None:
            return
        self.resection_engine.confirm(self.resection_preview)
        self.resection_tab.set_confirmed(True)
        self._show_accepted_plan("Resection plan confirmed.")

    def _undo_last_operation(self):
        """Take the last accepted cut out of the plan; nothing is ever rewritten."""
        if self.resection_engine is None or self.resection_engine.undo() is None:
            return
        self._show_accepted_plan("Last operation undone - the masks are untouched.")

    def _redo_last_operation(self):
        if self.resection_engine is None or self.resection_engine.redo() is None:
            return
        self._show_accepted_plan("Operation put back.")

    def _show_accepted_plan(self, message: str):
        """Draw and describe the plan as it now stands, after the last edit.

        Confirming, undoing and redoing change which operations have been
        accepted, not which surface is being previewed, so the scene answers with
        the cumulative specimen and remnant. The next preview then divides the
        liver this plan left, which is what makes a second cut a second cut.
        """
        state = self.resection_engine.accepted_state()
        self.resection_preview = None
        self.resection_tab.show_plan(state)
        if state is None:
            # Nothing is accepted any more: the liver is the whole organ again.
            self.resection_tab.reset_plan()
            self.viewer.clear_resection()
            cut = self.resection_tab.current_cut()
            if cut is not None:
                self._draw_cut_surface(cut)
        else:
            # A plan of one flat cut is still that cut, so it is shown the same
            # way it was previewed: the same clipped halves, not a staircase
            # version of them arriving the moment the user agrees. Two or more
            # operations leave one plane that does not divide this liver, and the
            # halves come from their masks.
            cuts = self.resection_engine.history.cuts
            self.viewer.show_resection(state.resected, state.remaining,
                                       self.resection_tab.visible_regions(),
                                       cut=cuts[0] if len(cuts) == 1 else None)
        self.statusBar().showMessage(message)

    def cancel_resection(self):
        """Take the previewed cut away; what the user accepted stays accepted.

        The plan and the preview are different questions (§8.2): discarding a
        preview must not undo work already confirmed, and the cut face the
        preview drew belongs to the cut that has just been thrown away.
        """
        self.resection_tab.reset_plan()
        self.resection_preview = None
        if self.resection_engine is None:
            self.viewer.clear_resection()
            return
        self._show_accepted_plan("Preview cancelled - the plan is unchanged.")

    def reset_resection_plan(self):
        """Back to the original liver: every accepted operation leaves the plan."""
        if self.resection_engine is None:
            return
        self.resection_engine.cancel()
        self.resection_preview = None
        self._show_accepted_plan("Plan reset - the masks are untouched.")