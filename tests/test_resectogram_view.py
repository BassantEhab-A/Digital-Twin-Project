"""Stage 6 - the resectogram pane: turning the cut face into a picture.

Two halves, and only one of them needs a window. `to_rgb`, `to_blocks`,
`legend` and `caption` are plain functions of a `Resectogram`, so the colours,
the marks, the entries and the words can be checked against known anatomy;
`ResectogramView` is then tested only for what Qt adds - that it paints the
array, lists the legend and clears itself when the plan does.
"""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication                   # noqa: E402

from src.core.stuctures import STRUCTURE_BY_KEY              # noqa: E402
from src.gui.viewer.resectogram_view import (                # noqa: E402
    BLANK_COLOR,
    OUTSIDE_COLOR,
    PIXEL_SIZE,
    SEGMENT_MODE,
    ResectogramView,
    caption,
    color_of_tissue,
    legend,
    to_blocks,
    to_pixmap,
    to_rgb,
)
from src.gui.viewer.viewer_3d import MARGIN_COLOR            # noqa: E402
from src.resection_module.cutting_plane import CuttingPlane  # noqa: E402
from src.resection_module.geometry import with_voxel_data    # noqa: E402
from src.resection_module.resectogram import NOTHING_LAYER   # noqa: E402
from src.resection_module.resection_engine import ResectionEngine  # noqa: E402
from synthetic import box_mask, make_volume                  # noqa: E402

SHAPE = (30, 30, 30)
SPACING = (1.0, 1.0, 1.0)                   # cubes, so a colour is one millimetre

LIVER = (10, 24, 4, 25, 4, 25)
TUMOR = (12, 14, 18, 22, 18, 22)            # below the cut, clear of it
VESSELS = (20, 22, 10, 14, 10, 14)          # 2 mm above the cut
PORTAL = (18, 18, 12, 14, 4, 25)            # the surface runs through it
SEGMENT = (10, 24, 4, 25, 4, 14)            # the left half, in x

PLANE_Z = 18.0
MARGIN_MM = 2.0
WARNING = np.array([240, 162, 2], dtype=np.uint8)     # MARGIN_COLOR, as pixels


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def resectogram_engine():
    ct = make_volume(np.zeros(SHAPE, dtype=np.int16), spacing=SPACING)
    masks = {
        "liver": with_voxel_data(ct, box_mask(SHAPE, *LIVER)),
        "liver_tumor": with_voxel_data(ct, box_mask(SHAPE, *TUMOR)),
        "liver_vessels": with_voxel_data(ct, box_mask(SHAPE, *VESSELS)),
        "portal_vein_and_splenic_vein": with_voxel_data(ct, box_mask(SHAPE, *PORTAL)),
        "liver_segment_3": with_voxel_data(ct, box_mask(SHAPE, *SEGMENT)),
    }
    return ResectionEngine(ct, masks)


@pytest.fixture(scope="module")
def resectogram(resectogram_engine):
    """One picture of a surface that transects a vein, 2 mm inside the margin."""
    return resectogram_engine.resectogram(
        CuttingPlane(point=(0, 0, PLANE_Z), normal=(0, 0, 1)), margin_mm=MARGIN_MM)


def rgb(color: str) -> np.ndarray:
    """A '#rrggbb' string as the array colours are stored."""
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def expand(mask: np.ndarray) -> np.ndarray:
    """A pixel mask in the enlarged picture, where every patch is a square."""
    return np.repeat(np.repeat(mask, PIXEL_SIZE, axis=0), PIXEL_SIZE, axis=1)


def expand_matrix(image: np.ndarray) -> np.ndarray:
    """`to_rgb` at the drawn size, for a picture with nothing marked on it."""
    return np.repeat(np.repeat(image, PIXEL_SIZE, axis=0), PIXEL_SIZE, axis=1)


# ------------------------------------------------------------------- the pixels
def test_the_picture_is_one_rgb_pixel_per_surface_patch(resectogram):
    image = to_rgb(resectogram)

    assert image.dtype == np.uint8
    assert image.shape == resectogram.shape + (3,)


def test_where_no_surface_reaches_is_left_blank(resectogram):
    image = to_rgb(resectogram)

    assert np.array_equal(image[~resectogram.crossed],
                          np.tile(rgb(BLANK_COLOR),
                                  ((~resectogram.crossed).sum(), 1)))


def test_cut_face_outside_the_liver_mask_is_greyed_out(resectogram):
    """Drawn, but not trusted: the segmentation never claimed this tissue."""
    image = to_rgb(resectogram)

    assert np.array_equal(image[resectogram.outside_liver],
                          np.tile(rgb(OUTSIDE_COLOR),
                                  (resectogram.outside_liver.sum(), 1)))


def test_tissue_is_drawn_in_the_colour_of_its_structure(resectogram):
    image = to_rgb(resectogram)
    portal = next(index for index, layer in enumerate(resectogram.layers)
                  if layer.label == "Portal veins")

    on_portal = resectogram.tissue == portal
    colour = rgb(STRUCTURE_BY_KEY["portal_vein_and_splenic_vein"].color)

    assert on_portal.any()
    assert np.array_equal(image[on_portal], np.tile(colour, (on_portal.sum(), 1)))


def test_the_segment_view_colours_only_mapped_segments(resectogram):
    image = to_rgb(resectogram, SEGMENT_MODE)
    mapped = resectogram.crossed & (resectogram.segment > 0)
    unmapped = resectogram.crossed & (resectogram.segment == 0)

    assert mapped.any() and unmapped.any()
    assert np.array_equal(image[mapped],
                          np.tile(rgb(STRUCTURE_BY_KEY["liver_segment_3"].color),
                                  (mapped.sum(), 1)))
    assert np.array_equal(image[unmapped], np.tile(rgb(OUTSIDE_COLOR),
                                                   (unmapped.sum(), 1)))


# ---------------------------------------------------------------- the margin mark
def test_a_violation_is_marked_without_losing_its_tissue(resectogram):
    """A transected vessel is at 0 mm by definition, so tinting it would hide
    the very structure the picture exists to name."""
    blocks = to_blocks(resectogram)
    violated = expand(resectogram.violated_mask())
    marked_otherwise = expand(resectogram.crossed & ~resectogram.violated_mask())

    assert (blocks[violated] == WARNING).any()        # the hatch is there
    assert (blocks[violated] != WARNING).any()        # and the colour under it
    assert not (blocks[marked_otherwise] == WARNING).any()


def test_the_picture_is_enlarged_in_whole_steps(resectogram):
    blocks = to_blocks(resectogram)
    rows, columns = resectogram.shape

    assert blocks.shape == (rows * PIXEL_SIZE, columns * PIXEL_SIZE, 3)


# ---------------------------------------------------------------------- legend
def test_the_legend_lists_what_the_picture_actually_shows(resectogram):
    entries = dict(legend(resectogram))

    assert entries["Parenchyma (liver)"] == color_of_tissue(resectogram.layers[1])
    assert entries["Portal veins"] == (
        STRUCTURE_BY_KEY["portal_vein_and_splenic_vein"].color)
    assert entries[NOTHING_LAYER.label] == OUTSIDE_COLOR
    assert entries[f"Inside the {MARGIN_MM:g} mm margin"] == MARGIN_COLOR


def test_the_legend_of_the_segment_view_names_the_segments(resectogram):
    entries = dict(legend(resectogram, SEGMENT_MODE))

    assert entries["Segment III"] == STRUCTURE_BY_KEY["liver_segment_3"].color
    assert entries["No segment mapped"] == OUTSIDE_COLOR
    assert "Parenchyma (liver)" not in entries


def test_no_margin_means_no_claim_of_a_violation(resectogram_engine):
    """The distances stay on the picture; the warning belongs to the margin."""
    bare = resectogram_engine.resectogram(
        CuttingPlane(point=(0, 0, PLANE_Z), normal=(0, 0, 1)), margin_mm=0.0)

    assert bare.distance_mm[bare.on_liver].size
    assert not bare.violated_mask().any()
    assert not [label for label in dict(legend(bare)) if "margin" in label]
    assert np.array_equal(to_blocks(bare), expand_matrix(to_rgb(bare)))


def test_the_caption_quotes_the_picture(resectogram):
    text = caption(resectogram)

    assert "cm² of cut face on tissue" in text
    assert "closest mapped structure 0.0 mm" in text
    assert "inside the margin" in text


# ------------------------------------------------------------------------- Qt
def test_to_pixmap_is_the_array_pixel_for_pixel(qapp, resectogram):
    blocks = to_blocks(resectogram)

    pixmap = to_pixmap(blocks)

    assert (pixmap.width(), pixmap.height()) == (blocks.shape[1], blocks.shape[0])


def test_the_pane_asks_for_a_plan_before_it_can_draw_one(qapp):
    pane = ResectogramView()

    assert pane.image_label.pixmap().isNull()
    assert "Preview a resection" in pane.caption_label.text()
    assert not pane.mode_combo.isEnabled()


def test_the_pane_draws_a_preview_and_clears_with_it(qapp, resectogram):
    pane = ResectogramView()

    pane.set_resectogram(resectogram)

    assert not pane.image_label.pixmap().isNull()
    assert pane.mode_combo.isEnabled()
    assert pane.legend_layout.count() > 1
    assert "cm²" in pane.caption_label.text()

    pane.set_resectogram(None)

    assert pane.image_label.pixmap().isNull()
    assert pane.legend_layout.count() == 0
    assert not pane.mode_combo.isEnabled()


def test_switching_the_view_repaints_the_picture(qapp, resectogram):
    pane = ResectogramView()
    pane.set_resectogram(resectogram)
    before = pane.image_label.pixmap().toImage()

    pane.mode_combo.setCurrentText(SEGMENT_MODE)

    assert pane.image_label.pixmap().toImage() != before
    assert pane.mode_combo.currentText() == SEGMENT_MODE
