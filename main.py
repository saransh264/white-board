"""Entry point for the AI-Powered Virtual Gesture Whiteboard application."""

import sys

# Import mediapipe before PyQt5 on Windows to avoid _framework_bindings DLL init conflict
import mediapipe as _mp  # noqa: F401
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication

from interface import MainWindow


def main() -> int:
    """Initialize Qt application and launch the main whiteboard window."""
    app = QApplication(sys.argv)
    app.setApplicationName("AI Virtual Gesture Whiteboard")
    app.setFont(QFont("Segoe UI", 10))

    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
