"""Record the README demo by driving the real main window on a 3D-IRCADb case.

Usage (from the project root):

    python -m scripts.record_demo C:/data/3Dircadb1/3Dircadb1.1

Needs the masks and vascular graphs of the case in results/<case>/ (README, "Demo").
They are loaded as with "Load Saved Masks Only": no model is run and nothing is
written to results/. Every number shown is computed by the app during the recording.

Writes docs/demo/demo.gif and docs/demo/<step>.png.
Exit codes: 0 recorded, 1 stopped.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUTPUT = Path("docs/demo")
WINDOW = (1500, 940)
GIF_WIDTH = 1100
CAPTION_HEIGHT = 44
SWEEP_MM = (60, 50, 40, 30, 20, 10)     # plane offsets, from the tip of the right lobe inwards
NEEDED = ("liver", "liver_tumor", "portal_vein", "hepatic_vein", "liver_segment_1")


class Recorder:
    """Screenshots of the window, each with a caption and a duration."""

    def __init__(self, app, window):
        self.app, self.window = app, window
        self.frames, self.durations = [], []
        self.font = ImageFont.load_default(size=22)

    def settle(self, done=lambda: True, seconds=60.0, at_least=0.3):
        """Let the app work until done() is true."""
        start = time.monotonic()
        while not done() or time.monotonic() - start < at_least:
            if time.monotonic() - start > seconds:
                raise TimeoutError("The app did not finish a step of the demo in time.")
            self.app.processEvents()
            time.sleep(0.01)

    def shot(self, caption, ms, name=None):
        image = self._grab()
        framed = Image.new("RGB", (image.width, image.height + CAPTION_HEIGHT), "#1f2937")
        framed.paste(image, (0, CAPTION_HEIGHT))
        ImageDraw.Draw(framed).text((16, 9), caption, fill="white", font=self.font)
        if name:
            framed.save(OUTPUT / f"{name}.png", optimize=True)
        height = round(framed.height * GIF_WIDTH / framed.width)
        self.frames.append(framed.resize((GIF_WIDTH, height), Image.LANCZOS))
        self.durations.append(ms)

    def _grab(self) -> Image.Image:
        """Qt cannot grab the OpenGL area of the 3D view, so VTK renders that part."""
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QImage

        pixmap = self.window.grab()
        scale = pixmap.devicePixelRatio()
        q = pixmap.toImage().convertToFormat(QImage.Format_RGB888)
        rows = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())
        image = Image.fromarray(rows[:, :3 * q.width()].reshape(q.height(), q.width(), 3).copy())
        plotter = self.window.viewer.view_3d.plotter
        widget = plotter.interactor
        corner = widget.mapTo(self.window, QPoint(0, 0))
        size = round(widget.width() * scale), round(widget.height() * scale)
        scene = Image.fromarray(np.asarray(plotter.screenshot(return_img=True))[..., :3])
        image.paste(scene.resize(size, Image.LANCZOS),
                    (round(corner.x() * scale), round(corner.y() * scale)))
        return image

    def save_gif(self, path):
        # One palette for all frames: colours do not flicker from step to step.
        sheet = Image.new("RGB", (GIF_WIDTH, sum(f.height for f in self.frames)))
        y = 0
        for frame in self.frames:
            sheet.paste(frame, (0, y))
            y += frame.height
        palette = sheet.quantize(256, method=Image.Quantize.MEDIANCUT)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                       duration=self.durations)


def _scroll_to(window, widget):
    area = window.tabs.currentWidget()
    area.ensureWidgetVisible(widget, 0, 0)
    area.verticalScrollBar().setValue(widget.mapTo(area.widget(), widget.rect().topLeft()).y())


def record(app, window, case_dir):
    from src.io.dicom_io import load_dicom

    rec, view = Recorder(app, window), window.viewer.view_3d
    manager, tab = window.case_manager, window.resection_tab

    # 1. CT
    volume = load_dicom(str(case_dir))
    manager.set_dicom_case(case_dir, volume)
    missing = [k for k in NEEDED if k not in manager.existing_mask_keys()]
    if missing:
        raise FileNotFoundError(f"Missing in results/{manager.case_name}: {', '.join(missing)}")
    window._display_loaded_volume(volume)
    window.data_tab.file_label.setText(f"DICOM\n{manager.case_name}")
    window._refresh_segment_button()
    rec.settle()
    rec.shot(f"1. Load a CT  -  {manager.case_name}, {volume.voxel_data.shape[0]} slices", 2000)

    # 2. masks, seen where the tumour (else the liver) is largest
    window._show_tab(window.segmentation_tab)
    window.segmentation_tab.load_saved_button.click()
    # The expert veins replace the TotalSegmentator vessels, as in the vessel analysis.
    for key in ("liver_vessels", "portal_vein_and_splenic_vein"):
        window.segmentation_tab.visibility_checks[key].setChecked(False)
    target = manager.masks["liver_tumor"].voxel_data
    if not target.any():
        target = manager.masks["liver"].voxel_data
    z = int(np.argmax((target > 0).sum(axis=(1, 2))))
    y, x = (int(round(c)) for c in np.argwhere(target[z] > 0).mean(axis=0))
    window.viewer._set_crosshair(x, y, z)
    rec.settle(lambda: view._scene_ready, at_least=1.0)
    rec.shot("2. Liver, tumours, portal and hepatic veins in 2D and 3D", 3000, "1_structures")

    # 3. Couinaud segments
    checks = window.segmentation_tab.visibility_checks
    segments = [k for k in checks if k.startswith("liver_segment_")]
    checks["liver"].setChecked(False)
    for key in segments:
        checks[key].setChecked(True)
    rec.settle(at_least=1.0)
    rec.shot("3. Couinaud segments I - VIII", 2500, "2_couinaud")
    for key in segments:
        checks[key].setChecked(False)
    checks["liver"].setChecked(True)
    rec.settle()

    # 4. plane: every position is really cut, volumes are updated live
    controller = window.resection_controller
    controller.start_resection()
    _scroll_to(window, tab.plane_group)
    for offset in SWEEP_MM:
        tab.offset_slider.setValue(round(2 * offset))        # half-millimetre steps
        rec.settle(lambda: abs(tab.plane_controls()["offset_mm"] - offset) < 0.5, at_least=0.25)
        percent = 100 * controller.resection["result"].remnant_fraction
        rec.shot(f"4. Move the cutting plane  -  remnant {percent:.1f} %", 600)

    # 5. vessels
    rec.settle(lambda: controller.resection["assessment"] is not None)
    assessment = controller.resection["assessment"]
    _scroll_to(window, tab.assessment_group)
    rec.settle()
    rec.shot(f"5. Vessel check  -  {assessment.level}: cut vessels and affected branches "
             "are highlighted", 4000, "3_vessel_check")

    # 6. validation
    tab.validate_button.click()
    rec.settle(lambda: controller.resection["assessment"] is not None)
    result = controller.resection["result"]
    _scroll_to(window, tab.results_group)
    rec.settle()
    rec.shot(f"6. Validated on the original voxels  -  remnant {result.retained_ml:.0f} mL "
             f"({100 * result.remnant_fraction:.1f} %), checks "
             f"{'passed' if result.validation.passed else 'FAILED'}", 4000, "4_validated")
    controller.end_resection()
    return rec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case_dir", type=Path, help="one case folder, e.g. 3Dircadb1.1")
    args = parser.parse_args(argv)

    from src.gui.main_window import MainWindow          # sets the Qt binding first
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    app = QApplication([])
    window = MainWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.resize(*WINDOW)
    window.show()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        rec = record(app, window, args.case_dir.resolve())
    except (ValueError, OSError) as error:
        print(f"STOPPED - {error}", file=sys.stderr)
        return 1
    finally:
        window.close()
    path = OUTPUT / "demo.gif"
    rec.save_gif(path)
    print(f"{len(rec.frames)} frames -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
