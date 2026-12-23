"""Qt user interface.

Matplotlib and pyvistaqt choose their Qt binding when they are first imported, and
PyQt5 may be installed next to PySide6. This runs before any module of the package.
"""
import os

os.environ.setdefault("QT_API", "pyside6")
