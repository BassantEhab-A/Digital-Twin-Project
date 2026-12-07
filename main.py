"""  This module is intentionally kept small. Its only responsibility is to create the Qt application, create the main window, 
    and start the GUI event loop.

    Medical-image loading, visualization, and segmentation are implemented in separate modules so that the application can
    grow without turning main.py into a large monolithic script.  """

import os
import logging

from dotenv import load_dotenv

load_dotenv()

_log_level = getattr(
    logging,
    os.environ.get("LIVER_LOG_LEVEL", "INFO").upper(),
    logging.INFO,
)
logging.basicConfig(
    level=_log_level,
    filename=os.environ.get("LIVER_LOG_FILE") or None,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# Tell Matplotlib to use PySide6 as its Qt binding.
# This must be defined before importing Matplotlib/Qt-based viewer modules,
# especially because both PyQt5 and PySide6 may exist in the environment.
os.environ.setdefault("QT_API", os.environ.get("QT_API", "PySide6"))

# Limit the number of CPU threads used by numerical libraries and nnU-Net.
# These settings helped keep TotalSegmentator memory usage manageable.
os.environ.setdefault(
    "nnUNet_n_proc_DA", os.environ.get("NNUNET_N_PROC_DA", "0")
)
os.environ.setdefault(
    "nnUNet_n_proc_preprocessing",
    os.environ.get("NNUNET_N_PROC_PREPROCESSING", "0"),
)
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))
os.environ.setdefault("MKL_NUM_THREADS", os.environ.get("MKL_NUM_THREADS", "1"))

from PySide6.QtWidgets import QApplication

from src.gui.main_window import MainWindow


def main():
    """Create and launch the Liver Digital Twin application."""

    app = QApplication([])

    window = MainWindow()
    window.show()

    app.exec()


if __name__ == "__main__":
    main()
