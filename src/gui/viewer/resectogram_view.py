"""The resectogram pane - plan Stage 6.

The 3D view can only show the patch of cut face that happens to face the camera,
so this draws the whole face at once: one square per patch of tissue the surface
runs through, coloured by what it is and hatched where it sits inside the safety
margin.

The colour of a square and the margin mark are kept apart on purpose. A
transected vessel is by definition as close to the cut as it can be, so tinting
violations would recolour exactly the structures the picture exists to name.

Everything that decides a colour is a plain function of a `Resectogram`, so the
picture can be checked without a window; only `ResectogramView` itself is Qt,
and it touches no VTK.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from src.core.stuctures import STRUCTURE_BY_KEY
from src.gui.viewer.viewer_3d import MARGIN_COLOR
from src.resection_module.resectogram import NOTHING_LAYER

# Screen pixels per resectogram pixel. The picture is a few tens of pixels on a
# side, so it is enlarged by whole steps: every patch stays a square, and the
# hatch that marks a violation has room to read as one.
PIXEL_SIZE = 9
HATCH_STEP = 3                 # pixels between the diagonal lines of a violation

TISSUE_MODE = "Tissue the surface runs through"
SEGMENT_MODE = "Couinaud segments"
MODES = (TISSUE_MODE, SEGMENT_MODE)

OUTSIDE_COLOR = "#dfe3e8"       # cut face, but outside the liver mask
BLANK_COLOR = "#ffffff"         # no cut surface reaches here

UNKNOWN_SEGMENT_COLOR = "#8a8f98"


def color_of_tissue(layer) -> str:
    """The colour one tissue layer is drawn in."""
    if layer is NOTHING_LAYER:
        return OUTSIDE_COLOR
    return STRUCTURE_BY_KEY[layer.structure].color


SEGMENT_COLORS = {s.label: s.color for s in STRUCTURE_BY_KEY.values()
                  if s.group == "couinaud"}


def to_rgb(resectogram, mode: str = TISSUE_MODE) -> np.ndarray:
    """The picture as (rows, columns, 3) uint8, one texel per surface patch.

    Rows increase along the frame's `v` axis and columns along `u`, so the image
    is the cut face seen from the direction the tool advanced - the same view
    the surgeon looks back along.
    """
    rows, columns = resectogram.shape
    image = np.full((rows, columns, 3), _rgb(BLANK_COLOR), dtype=np.uint8)

    if mode == SEGMENT_MODE:
        # Code 0 is "this patch carries no segment information": the face outside
        # the liver mask and the face in an unmapped segment look the same,
        # because in both cases the picture has no claim to make.
        palette = [_rgb(OUTSIDE_COLOR)]
        palette += [_rgb(SEGMENT_COLORS.get(label, UNKNOWN_SEGMENT_COLOR))
                    for label in resectogram.segment_labels[1:]]
        codes = resectogram.segment
    else:
        palette = [_rgb(OUTSIDE_COLOR)]
        palette += [_rgb(color_of_tissue(layer)) for layer in resectogram.layers[1:]]
        codes = resectogram.tissue

    image[resectogram.crossed] = np.take(palette, codes[resectogram.crossed], axis=0)
    return image


def to_blocks(resectogram, mode: str = TISSUE_MODE,
              pixel_size: int = PIXEL_SIZE) -> np.ndarray:
    """`to_rgb` enlarged in whole steps, with the margin violations hatched."""
    blocks = np.repeat(np.repeat(to_rgb(resectogram, mode), pixel_size, axis=0),
                       pixel_size, axis=1)
    violated = np.repeat(np.repeat(resectogram.violated_mask(), pixel_size, 0),
                         pixel_size, 1)
    blocks[violated & _hatch(pixel_size, blocks.shape[:2])] = _rgb(MARGIN_COLOR)
    return blocks


def _hatch(pixel_size: int, shape: tuple) -> np.ndarray:
    """A diagonal stripe over every pixel, so a marked square keeps its colour."""
    rows, columns = np.indices(shape)
    return (rows + columns) % HATCH_STEP == 0


def legend(resectogram, mode: str = TISSUE_MODE) -> list:
    """What the colours mean, restricted to what the picture actually shows."""
    if mode == SEGMENT_MODE:
        shown = set(int(code) for code in np.unique(resectogram.segment) if code)
        entries = [(label, SEGMENT_COLORS.get(label, UNKNOWN_SEGMENT_COLOR))
                   for index, label in enumerate(resectogram.segment_labels)
                   if index in shown]
        if (resectogram.crossed & (resectogram.segment == 0)).any():
            entries.insert(0, ("No segment mapped", OUTSIDE_COLOR))
    else:
        shown = set(int(code) for code in np.unique(resectogram.tissue) if code)
        entries = [(layer.label, color_of_tissue(layer))
                   for index, layer in enumerate(resectogram.layers)
                   if index in shown]
        if resectogram.outside_liver.any():
            entries.insert(0, (NOTHING_LAYER.label, OUTSIDE_COLOR))

    if resectogram.violated_mask().any():
        entries.append((f"Inside the {resectogram.margin_mm:g} mm margin",
                        MARGIN_COLOR))
    return entries


def caption(resectogram) -> str:
    """One line of the numbers the picture stands on."""
    statistics = resectogram.statistics()
    parts = [f"{statistics['projected_surface_cm2']:.1f} cm² of cut face on tissue"]
    if statistics["nearest_structure_mm"] is not None:
        parts.append("closest mapped structure "
                     f"{statistics['nearest_structure_mm']:.1f} mm")
    if statistics["at_risk_cm2"]:
        parts.append(f"{statistics['at_risk_cm2']:.1f} cm² inside the margin")
    return " · ".join(parts)


def to_pixmap(rgb: np.ndarray) -> QPixmap:
    """The array as a pixmap, pixel for pixel."""
    rows, columns, _ = rgb.shape
    image = QImage(rgb.data, columns, rows, 3 * columns,
                   QImage.Format_RGB888).copy()      # own the bytes, not numpy's
    return QPixmap.fromImage(image)


def _rgb(color: str) -> np.ndarray:
    q_color = QColor(color)
    return np.array([q_color.red(), q_color.green(), q_color.blue()], dtype=np.uint8)


class ResectogramView(QWidget):
    """The cut-surface picture, its legend and the numbers behind it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._resectogram = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        header = QHBoxLayout()
        header.addWidget(QLabel("Cut surface seen flat"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(MODES)
        self.mode_combo.currentIndexChanged.connect(self._refresh)
        header.addWidget(self.mode_combo, 1)
        layout.addLayout(header)

        self.image_label = QLabel()
        self.image_label.setMinimumHeight(220)
        self.image_label.setStyleSheet("background:#ffffff; border:1px solid #c3c8d0;")
        layout.addWidget(self.image_label, 1)

        self.legend_label = QWidget()
        self.legend_layout = QHBoxLayout(self.legend_label)
        self.legend_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.legend_label)

        self.caption_label = QLabel("")
        self.caption_label.setWordWrap(True)
        self.caption_label.setStyleSheet("color:#444; font-size:11px;")
        layout.addWidget(self.caption_label)

        self._refresh()

    def set_resectogram(self, resectogram) -> None:
        """Show one plan's cut face; None clears the pane."""
        self._resectogram = resectogram
        self._refresh()

    def _refresh(self) -> None:
        self._clear_legend()
        if self._resectogram is None:
            self.image_label.clear()
            self.caption_label.setText("Preview a resection to see its cut face.")
            self.mode_combo.setEnabled(False)
            return

        self.mode_combo.setEnabled(True)
        mode = self.mode_combo.currentText()
        self.image_label.setPixmap(to_pixmap(to_blocks(self._resectogram, mode)))
        for label, color in legend(self._resectogram, mode):
            self.legend_layout.addWidget(_swatch(color))
            self.legend_layout.addWidget(QLabel(label))
        self.legend_layout.addStretch()
        self.caption_label.setText(caption(self._resectogram))

    def _clear_legend(self) -> None:
        while self.legend_layout.count():
            widget = self.legend_layout.takeAt(0).widget()
            if widget is not None:              # the trailing stretch has none
                widget.deleteLater()


def _swatch(color: str) -> QLabel:
    box = QLabel()
    box.setFixedSize(14, 14)
    box.setStyleSheet(f"background:{color}; border:1px solid #9aa0a8;")
    return box
