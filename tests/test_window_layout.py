"""The window's split: scrollable panels on the left, the 2x2 grid on the right.

MainWindow itself builds a VTK render window, which a headless run cannot make,
so these tests assemble the same two columns with a widget that behaves exactly
like the grid does - `Ignored` size policy, a 150 px minimum, all of the stretch
- and ask the one question the layout has to answer: does wrapping the panels in
scroll areas change the space the grid gets?
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import (                                    # noqa: E402
    QApplication,
    QHBoxLayout,
    QSizePolicy,
    QTabWidget,
    QWidget,
)

from src.gui.main_window import MainWindow                         # noqa: E402
from src.gui.tabs import data_tab, resection_tab, segmentation_tab  # noqa: E402

LABELS = ("Data", "Segmentation", "Resection")


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def plain_tabs():
    widget = QTabWidget()
    for page, label in zip((data_tab.DataTab(), segmentation_tab.SegmentationTab(),
                            resection_tab.ResectionTab()), LABELS):
        widget.addTab(page, label)
    return widget


def scrolled_tabs():
    widget = QTabWidget()
    for page, label in zip((data_tab.DataTab(), segmentation_tab.SegmentationTab(),
                            resection_tab.ResectionTab()), LABELS):
        widget.addTab(MainWindow._scrollable(page), label)
    return widget


def two_columns(tab_widget, size=(1400, 900)):
    """The window's layout around a stand-in grid; returns the two widths it gives.

    The tab widget and the window are kept alive together, because Qt deletes a
    widget as soon as Python drops it and the measurement would be meaningless.
    """
    window = QWidget()
    grid = QWidget()
    grid.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
    grid.setMinimumSize(150, 150)

    layout = QHBoxLayout(window)
    layout.addWidget(tab_widget, 0)
    layout.addWidget(grid, 1)

    window.resize(*size)
    window.show()
    QApplication.processEvents()
    return window, tab_widget, grid


def test_the_grid_keeps_the_width_the_panels_left_it(qapp):
    """Scrolling is the panel's own business; the column it lives in does not move."""
    plain_window, plain_tabs_widget, plain_grid = two_columns(plain_tabs())
    scrolled_window, scrolled_tabs_widget, scrolled_grid = two_columns(scrolled_tabs())

    assert scrolled_tabs_widget.width() == plain_tabs_widget.width()
    assert scrolled_grid.width() == plain_grid.width()
    assert scrolled_grid.width() > 0            # the window really was laid out


@pytest.mark.parametrize("size", [(1400, 900), (1200, 700), (1000, 600)])
def test_the_grid_keeps_that_width_at_any_window_size(qapp, size):
    """Not just at the size the window opens at: the panels never touch the grid.

    A shorter window is where the difference shows - plain, the panel demands
    more height than there is and the bottom of it is unreachable.
    """
    plain_window, _, plain_grid = two_columns(plain_tabs(), size)
    scrolled_window, _, scrolled_grid = two_columns(scrolled_tabs(), size)

    assert plain_window.width() == scrolled_window.width() == size[0]
    assert scrolled_grid.width() == plain_grid.width()


def test_a_long_panel_no_longer_decides_how_tall_the_window_must_be(qapp):
    """The Resection tab is taller than the window it opens in; the grid must not care.

    Laid out plain, the window's own minimum height is the panel's demand, so the
    window cannot even be shown at the 900 px it resizes itself to and the bottom
    of the panel is unreachable. Scrolled, the window is free to be short.
    """
    plain_window, plain_tabs_widget, _ = two_columns(plain_tabs())
    scrolled_window, scrolled_tabs_widget, _ = two_columns(scrolled_tabs())

    assert plain_window.minimumSizeHint().height() > 900
    assert scrolled_window.minimumSizeHint().height() < 300
    assert scrolled_tabs_widget.width() == plain_tabs_widget.width()


def test_the_widest_panel_is_still_handed_the_width_it_asked_for(qapp):
    """The grid's price, stated exactly: the Resection panel is one gutter wider
    than its viewport, so the sideways bar covers the scrollbar and nothing else.

    The panel is never clipped and the grid never shrinks; what the vertical
    scrollbar takes from the column, the horizontal one gives back on request.
    """
    panel = resection_tab.ResectionTab()
    area = MainWindow._scrollable(panel)
    tabs = QTabWidget()
    tabs.addTab(area, "Resection")

    window, scrolled_tabs, grid = two_columns(tabs)

    assert window.width() == 1400 and scrolled_tabs is tabs
    assert panel.width() == area.viewport().width() + area.verticalScrollBar().width()
    assert area.horizontalScrollBar().maximum() == area.verticalScrollBar().width()
    assert area.verticalScrollBar().maximum() > 0        # the panel really does scroll
    assert grid.width() > 0
