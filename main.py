"""Entry point: read .env, set up logging, create the window, start the event loop.

Loading, display, segmentation and resection live in src/.
"""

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

# Limit the number of CPU threads used by numerical libraries and nnU-Net.
# These settings helped keep TotalSegmentator memory usage manageable.
os.environ.setdefault(
    "nnUNet_n_proc_DA", os.environ.get("NNUNET_N_PROC_DA", "0")
)
os.environ.setdefault(
    "nnUNet_n_proc_preprocessing",
    os.environ.get("NNUNET_N_PROC_PREPROCESSING", "0"),
)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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
