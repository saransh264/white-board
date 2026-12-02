"""Reusable UI components for the Virtual Gesture Whiteboard."""

from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

import config


def bgr_to_qpixmap(bgr_image: np.ndarray) -> QPixmap:
    """Convert an OpenCV BGR NumPy array to a Qt QPixmap."""
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class GestureStatusBadge(QFrame):
    """Displays the active gesture state, color dot, and clear-hold progress."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self._dot = QLabel()
        self._dot.setFixedSize(10, 10)
        self._dot.setStyleSheet("border-radius: 5px; background-color: #94A3B8;")

        self._label = QLabel("No Hand Detected")
        self._label.setStyleSheet("font-weight: 600; font-size: 13px; color: #0F172A;")

        top_row.addWidget(self._dot)
        top_row.addWidget(self._label)
        top_row.addStretch()
        layout.addLayout(top_row)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(5)
        self._progress.setVisible(False)
        self._progress.setStyleSheet(
            "QProgressBar { background: #E2E8F0; border-radius: 2px; }"
            "QProgressBar::chunk { background: #DC2626; border-radius: 2px; }"
        )
        layout.addWidget(self._progress)

    def set_gesture(self, gesture_key: str, clear_progress: float = 0.0) -> None:
        label, hex_color = config.GESTURE_META.get(
            gesture_key, ("Unknown", "#64748B")
        )
        self._label.setText(label)
        self._dot.setStyleSheet(
            f"border-radius: 5px; background-color: {hex_color};"
        )
        if gesture_key == "CLEAR_HOLD" and clear_progress > 0.0:
            self._progress.setVisible(True)
            self._progress.setValue(int(clear_progress * 100))
        else:
            self._progress.setVisible(False)
            self._progress.setValue(0)


class ColorIndicator(QFrame):
    """Displays the currently selected pen color swatch and name."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusCard")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        title = QLabel("Pen:")
        title.setStyleSheet("font-size: 12px; color: #475569; font-weight: 500;")

        self._swatch = QLabel()
        self._swatch.setFixedSize(16, 16)

        self._name = QLabel("Black")
        self._name.setStyleSheet("font-size: 13px; color: #0F172A; font-weight: 600;")

        layout.addWidget(title)
        layout.addWidget(self._swatch)
        layout.addWidget(self._name)
        layout.addStretch()

        self.set_color(config.PEN_COLORS[0].name, config.PEN_COLORS[0].hex_code)

    def set_color(self, name: str, hex_code: str) -> None:
        self._name.setText(name)
        self._swatch.setStyleSheet(
            f"background-color: {hex_code}; border-radius: 8px; border: 1px solid #CBD5E1;"
        )


class GestureGuidePanel(QFrame):
    """Compact reference panel explaining supported hand gestures."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("SideCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        header = QLabel("Gesture Guide")
        header.setStyleSheet("font-size: 13px; font-weight: 700; color: #0F172A;")
        layout.addWidget(header)

        items = [
            ("1 Finger (Index)", "Write / Draw"),
            ("2 Fingers (Index + Mid)", "Erase Region"),
            ("Open Palm", "Pause / Move"),
            ("Thumb + Index Pinch", "Select Toolbar"),
            ("Closed Fist (Hold)", "Clear Canvas"),
            ("No Hand", "Stop Stroke"),
        ]
        for gesture_name, action in items:
            row = QHBoxLayout()
            row.setSpacing(6)
            g_lbl = QLabel(gesture_name)
            g_lbl.setStyleSheet("font-size: 11.5px; font-weight: 600; color: #1E293B;")
            a_lbl = QLabel(action)
            a_lbl.setStyleSheet("font-size: 11.5px; color: #64748B;")
            a_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(g_lbl)
            row.addStretch()
            row.addWidget(a_lbl)
            layout.addLayout(row)


class VideoPreviewWidget(QLabel):
    """Displays the live webcam feed with hand landmarks."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("VideoPreview")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(280, 190)
        self.setText("Initializing camera...")
        self.setStyleSheet(
            "QLabel#VideoPreview {"
            "  background-color: #0F172A;"
            "  color: #94A3B8;"
            "  border-radius: 10px;"
            "  border: 1px solid #334155;"
            "  font-size: 12px;"
            "}"
        )

    def update_frame(self, bgr_frame: np.ndarray) -> None:
        pixmap = bgr_to_qpixmap(bgr_frame)
        scaled = pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(scaled)

    def show_error(self, message: str) -> None:
        self.setPixmap(QPixmap())
        self.setText(message)


class WhiteboardView(QWidget):
    """Interactive whiteboard display with live gesture cursor overlay."""

    mouse_draw = pyqtSignal(int, int)
    mouse_release = pyqtSignal()

    def __init__(
        self,
        canvas_width: int = config.CANVAS_WIDTH,
        canvas_height: int = config.CANVAS_HEIGHT,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

        self._pixmap: Optional[QPixmap] = None
        self._cursor_pos: Optional[Tuple[int, int]] = None
        self._cursor_mode: str = "NO_HAND"
        self._cursor_color: QColor = QColor("#2563EB")
        self._cursor_radius: int = 6
        self._mouse_pressed: bool = False

        self.setMinimumSize(640, 420)
        self.setMouseTracking(True)
        self.setStyleSheet("background-color: #E2E8F0; border-radius: 12px;")

    def update_canvas(
        self,
        canvas_bgr: np.ndarray,
        cursor_pos: Optional[Tuple[int, int]] = None,
        cursor_mode: str = "NO_HAND",
        cursor_hex: str = "#2563EB",
        cursor_radius: int = 6,
    ) -> None:
        self._pixmap = bgr_to_qpixmap(canvas_bgr)
        self._cursor_pos = cursor_pos
        self._cursor_mode = cursor_mode
        self._cursor_color = QColor(cursor_hex)
        self._cursor_radius = max(3, cursor_radius)
        self.update()

    def _display_rect(self) -> Tuple[int, int, int, int]:
        """Compute centered aspect-ratio-preserving rect inside the widget."""
        w = max(1, self.width())
        h = max(1, self.height())
        scale = min(w / self.canvas_width, h / self.canvas_height)
        dw = int(self.canvas_width * scale)
        dh = int(self.canvas_height * scale)
        dx = (w - dw) // 2
        dy = (h - dh) // 2
        return dx, dy, dw, dh

    def _widget_to_canvas(self, wx: int, wy: int) -> Optional[Tuple[int, int]]:
        dx, dy, dw, dh = self._display_rect()
        if dw <= 0 or dh <= 0:
            return None
        if not (dx <= wx <= dx + dw and dy <= wy <= dy + dh):
            return None
        cx = int((wx - dx) * self.canvas_width / dw)
        cy = int((wy - dy) * self.canvas_height / dh)
        return cx, cy

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._mouse_pressed = True
            pt = self._widget_to_canvas(event.x(), event.y())
            if pt is not None:
                self.mouse_draw.emit(pt[0], pt[1])

    def mouseMoveEvent(self, event) -> None:
        if self._mouse_pressed:
            pt = self._widget_to_canvas(event.x(), event.y())
            if pt is not None:
                self.mouse_draw.emit(pt[0], pt[1])

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._mouse_pressed:
            self._mouse_pressed = False
            self.mouse_release.emit()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        dx, dy, dw, dh = self._display_rect()

        # Subtle drop shadow / frame
        painter.setPen(QPen(QColor("#CBD5E1"), 1))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawRoundedRect(dx - 1, dy - 1, dw + 2, dh + 2, 10, 10)

        if self._pixmap is not None:
            painter.drawPixmap(dx, dy, dw, dh, self._pixmap)

        # Draw live hand pointer overlay
        if self._cursor_pos is not None and self._cursor_mode != "NO_HAND":
            cx, cy = self._cursor_pos
            sx = dx + (cx / self.canvas_width) * dw
            sy = dy + (cy / self.canvas_height) * dh
            scale = dw / self.canvas_width

            if self._cursor_mode == "DRAW":
                r = max(4.0, (self._cursor_radius / 2.0) * scale)
                painter.setPen(QPen(QColor("#FFFFFF"), 2))
                painter.setBrush(self._cursor_color)
                painter.drawEllipse(int(sx - r), int(sy - r), int(r * 2), int(r * 2))
            elif self._cursor_mode == "ERASE":
                r = max(8.0, (self._cursor_radius / 2.0) * scale)
                painter.setPen(QPen(QColor("#EA580C"), 2, Qt.DashLine))
                painter.setBrush(QColor(234, 88, 12, 30))
                painter.drawEllipse(int(sx - r), int(sy - r), int(r * 2), int(r * 2))
            elif self._cursor_mode == "SELECT":
                r = 11.0
                painter.setPen(QPen(QColor("#9333EA"), 2.5))
                painter.setBrush(QColor(147, 51, 234, 45))
                painter.drawEllipse(int(sx - r), int(sy - r), int(r * 2), int(r * 2))
            elif self._cursor_mode in ("PAUSE", "CLEAR_HOLD"):
                r = 7.0
                color = QColor("#DC2626") if self._cursor_mode == "CLEAR_HOLD" else QColor("#64748B")
                painter.setPen(QPen(color, 2))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(int(sx - r), int(sy - r), int(r * 2), int(r * 2))
