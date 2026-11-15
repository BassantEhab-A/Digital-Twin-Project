"""
2x2 quad layout: Axial | Sagittal over Coronal | 3D.
 
Synchronizes the crosshair across the three 2D panes and pushes
volume / mask updates to all four panes.
 
Masks are now a dict {structure key: MedicalVolume}; which of them are drawn
is controlled with a set of visible keys.
"""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout, QWidget, QSizePolicy

from src.gui.viewer.slice_viewer import (
    SliceView,
    PLANE_AXIAL,
    PLANE_CORONAL,
    PLANE_SAGITTAL,
)
from src.gui.viewer.viewer_3d import VolumeViewer3D


class QuadViewer(QWidget):
    """
    Top-left     : Axial
    Top-right    : Sagittal
    Bottom-left  : Coronal
    Bottom-right : 3D
    """

    crosshair_changed = Signal(int, int, int)
    # A gesture made in the 3D pane, relayed unchanged: the pane reports patient
    # millimetres and MainWindow decides what the plan does with them.
    plane_dragged = Signal(object)
    plane_placed = Signal(object)
    trace_finished = Signal(object)     # the loop the scissors closed

    def __init__(self, parent=None):
        super().__init__(parent)

        self.ct_volume = None
        self.mask_volume = None
        self.masks = {}
        self.visible_keys = set()  
        self.crosshair = (0, 0, 0)

        self.window_width = 300.0
        self.window_level = 50.0

        self._build_ui()

    # ------------------------------------------------------------------ UI
    @property
    def _slice_views(self):
        return (self.axial_view, self.sagittal_view, self.coronal_view)
    
    
    def _build_ui(self) -> None:
        self.axial_view = SliceView(PLANE_AXIAL)
        self.sagittal_view = SliceView(PLANE_SAGITTAL)
        self.coronal_view = SliceView(PLANE_CORONAL)
        self.view_3d = VolumeViewer3D()

        for view in (self.axial_view, self.sagittal_view, self.coronal_view):
            view.slice_changed.connect(self._on_slice_changed)
            view.voxel_clicked.connect(self._on_voxel_clicked)

        self.view_3d.plane_dragged.connect(self.plane_dragged.emit)
        self.view_3d.plane_placed.connect(self.plane_placed.emit)
        self.view_3d.trace_finished.connect(self.trace_finished.emit)

        layout = QGridLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addWidget(self.axial_view,    0, 0)
        layout.addWidget(self.sagittal_view, 0, 1)
        layout.addWidget(self.coronal_view,  1, 0)
        layout.addWidget(self.view_3d,       1, 1)
        # layout.setRowStretch(0, 1)
        # layout.setRowStretch(1, 1)
        # layout.setColumnStretch(0, 1)
        # layout.setColumnStretch(1, 1)

        for row in (0, 1):
            layout.setRowStretch(row, 1)
        for col in (0, 1):
            layout.setColumnStretch(col, 1)
        for pane in (*self._slice_views, self.view_3d):
            pane.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            pane.setMinimumSize(150, 150)

    # ---------------------------------------------------------- public API
    def set_volume(self, volume) -> None:
        self.ct_volume = volume
        self.mask_volume = None

        z, y, x = volume.voxel_data.shape
        self.crosshair = (x // 2, y // 2, z // 2)

        for view in (self.axial_view, self.sagittal_view, self.coronal_view):
            view.set_window(self.window_width, self.window_level)
            view.set_volume(volume)
            view.set_crosshair(*self.crosshair)

        self.view_3d.set_volume(volume)

    def set_masks(self, masks: dict, visible_keys) -> None:
        """Show a set of structure masks. Masks that don't fit the CT are skipped."""
        valid = {}
        for key, mask in masks.items():
            if (
                self.ct_volume is not None
                and mask.voxel_data.shape != self.ct_volume.voxel_data.shape
            ):
                print(f"[QuadViewer] '{key}' does not match the CT - skipped.")
                continue
            valid[key] = mask
 
        self.masks = valid
        self.visible_keys = set(visible_keys) & set(valid)
        for view in self._slice_views:
            view.set_masks(valid, self.visible_keys)
        self.view_3d.set_masks(valid, self.visible_keys)
 
    def set_mask_visible(self, key: str, visible: bool) -> None:
        if key not in self.masks:
            return
        if visible:
            self.visible_keys.add(key)
        else:
            self.visible_keys.discard(key)
        for view in self._slice_views:
            view.set_mask_visible(key, visible)
        self.view_3d.set_mask_visible(key, visible)

    def clear_masks(self) -> None:
        self.masks = {}
        self.visible_keys = set()
        for view in self._slice_views:
            view.clear_masks()
        self.view_3d.clear_masks()

    # ------------------------------------------------------ resection overlay
    def crosshair_mm(self):
        """Patient mm position of the crosshair (the centre of that voxel)."""
        if self.ct_volume is None:
            return None
        x, y, z = self.crosshair
        return self.ct_volume.voxel_to_patient((x + 0.5, y + 0.5, z + 0.5))

    def show_cut_surface(self, surface) -> None:
        self.view_3d.show_cut_surface(surface)

    def show_resection(self, resected, remaining, visibility=None,
                       margin_band=None, cut=None, margin_mm: float = 0.0) -> None:
        self.view_3d.show_resection(resected, remaining, visibility=visibility,
                                    margin_band=margin_band, cut=cut,
                                    margin_mm=margin_mm)

    def set_resection_visible(self, region: str, visible: bool) -> None:
        self.view_3d.set_resection_visible(region, visible)

    def clear_resection(self) -> None:
        self.view_3d.clear_resection()

    # ------------------------------------------------------- cut tools in 3D
    def set_cut_source(self, source) -> None:
        """Tell the 3D pane where a tool started from, in cut terms."""
        self.view_3d.set_cut_source(source)

    def set_cut_tools_available(self, available: bool) -> None:
        self.view_3d.set_tools_available(available)

    def set_method(self, method) -> None:
        """Which method the plan is being made of; only its tool gets the mouse."""
        self.view_3d.set_method(method)

    def move_plane_widget(self, point, normal) -> None:
        """Keep the flat plane's widget on the plane the controls describe."""
        self.view_3d.move_plane_widget(point, normal)

    def set_window_width(self, width: float) -> None:
        self.window_width = max(float(width), 1.0)
        self._push_window()

    def set_window_level(self, level: float) -> None:
        self.window_level = float(level)
        self._push_window()

    def set_slice(self, slice_index: int) -> None:
        if self.ct_volume is None:
            return
        z = int(np.clip(slice_index, 0, self.ct_volume.voxel_data.shape[0] - 1))
        x, y, _ = self.crosshair
        self._set_crosshair(x, y, z)

    def set_overlay_text(self, text: str) -> None:
        for view in (self.axial_view, self.sagittal_view, self.coronal_view):
            view.set_overlay_text(text)
    def shutdown(self) -> None:
        """Release the VTK render window. Call from MainWindow.closeEvent:
        Qt does not call closeEvent on child widgets when the window closes."""
        self.view_3d.shutdown()
 
    # ------------------------------------------------------------- private
    def _push_window(self) -> None:
        for view in (self.axial_view, self.sagittal_view, self.coronal_view):
            view.set_window(self.window_width, self.window_level)

    def _set_crosshair(self, x: int, y: int, z: int) -> None:
        if self.ct_volume is None:
            return
        shape = self.ct_volume.voxel_data.shape
        x = int(np.clip(x, 0, shape[2] - 1))
        y = int(np.clip(y, 0, shape[1] - 1))
        z = int(np.clip(z, 0, shape[0] - 1))

        self.crosshair = (x, y, z)

        for view in (self.axial_view, self.sagittal_view, self.coronal_view):
            view.set_crosshair(x, y, z)

        self.crosshair_changed.emit(x, y, z)

    # --------------------------------------------------------------- slots
    def _on_slice_changed(self, plane: str, new_index: int) -> None:
        if self.ct_volume is None:
            return
        x, y, z = self.crosshair

        if plane == PLANE_AXIAL:
            z = new_index
        elif plane == PLANE_CORONAL:
            y = new_index
        else:  # sagittal
            x = new_index

        self._set_crosshair(x, y, z)

    def _on_voxel_clicked(self, plane: str, u: int, v: int) -> None:
        if self.ct_volume is None:
            return
        x, y, z = self.crosshair

        if plane == PLANE_AXIAL:        # u = X, v = Y
            x, y = u, v
        elif plane == PLANE_CORONAL:    # u = X, v = Z
            x, z = u, v
        else:                           # sagittal: u = Y, v = Z
            y, z = u, v

        self._set_crosshair(x, y, z)