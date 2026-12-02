"""Main application window integrating webcam, vision pipeline, canvas, and UI."""

import time
from typing import Optional

import cv2
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import config
from drawing import DrawingEngine, ExportManager, WhiteboardCanvas
from interface.components import (
    ColorIndicator,
    GestureGuidePanel,
    GestureStatusBadge,
    VideoPreviewWidget,
    WhiteboardView,
)
from interface.toolbar import FloatingToolbar
from vision import CoordinateSmoother, GestureStateMachine, GestureType, HandTracker


class MainWindow(QMainWindow):
    """Primary desktop window for the AI-Powered Virtual Gesture Whiteboard."""

    def __init__(self, camera_index: int = config.DEFAULT_CAMERA_INDEX) -> None:
        super().__init__()
        self.setWindowTitle("AI Virtual Gesture Whiteboard")
        self.resize(1380, 840)
        self.setMinimumSize(1080, 680)

        self._camera_index = camera_index
        self._mirror_mode = config.DEFAULT_MIRROR_MODE
        self._active_color = config.PEN_COLORS[0]

        # Core modules
        self._canvas = WhiteboardCanvas()
        self._engine = DrawingEngine(self._canvas)
        self._tracker = HandTracker()
        self._gesture_sm = GestureStateMachine()
        self._smoother = CoordinateSmoother()

        # Camera & FPS state
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_ok: bool = False
        self._last_frame_time: float = time.monotonic()
        self._fps: float = 0.0

        self._build_ui()
        self._apply_styles()
        self._connect_signals()
        self._init_camera()

        # Frame processing loop
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._process_frame)
        self._timer.start(config.FRAME_INTERVAL_MS)

        # Initial render
        self._refresh_whiteboard_display()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(16)

        # Left/Main workspace column: Floating toolbar + Whiteboard
        workspace_col = QVBoxLayout()
        workspace_col.setSpacing(12)

        self._toolbar = FloatingToolbar()
        self._whiteboard = WhiteboardView()

        workspace_col.addWidget(self._toolbar)
        workspace_col.addWidget(self._whiteboard, stretch=1)

        # Right sidebar: Live webcam, telemetry, indicators, gesture guide
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(320)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(12, 12, 12, 12)
        side_layout.setSpacing(12)

        cam_header = QHBoxLayout()
        cam_title = QLabel("Live Camera")
        cam_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #0F172A;")
        self._fps_label = QLabel("0 FPS")
        self._fps_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #475569;")
        cam_header.addWidget(cam_title)
        cam_header.addStretch()
        cam_header.addWidget(self._fps_label)
        side_layout.addLayout(cam_header)

        self._video_preview = VideoPreviewWidget()
        side_layout.addWidget(self._video_preview)

        self._hand_status = QLabel("Hand: Not Detected")
        self._hand_status.setStyleSheet("font-size: 12px; font-weight: 600; color: #64748B;")
        side_layout.addWidget(self._hand_status)

        self._retry_cam_btn = QPushButton("Reconnect Camera")
        self._retry_cam_btn.setObjectName("ToolbarBtn")
        self._retry_cam_btn.setVisible(False)
        self._retry_cam_btn.clicked.connect(self._init_camera)
        side_layout.addWidget(self._retry_cam_btn)

        self._gesture_badge = GestureStatusBadge()
        side_layout.addWidget(self._gesture_badge)

        self._color_indicator = ColorIndicator()
        side_layout.addWidget(self._color_indicator)

        self._guide_panel = GestureGuidePanel()
        side_layout.addWidget(self._guide_panel)

        side_layout.addStretch()

        root_layout.addLayout(workspace_col, stretch=1)
        root_layout.addWidget(sidebar)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #F1F5F9;
            }
            QFrame#FloatingToolbar, QFrame#Sidebar {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
            }
            QFrame#StatusCard, QFrame#SideCard {
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
            }
            QPushButton#ToolbarBtn {
                background-color: #F8FAFC;
                color: #0F172A;
                border: 1px solid #CBD5E1;
                border-radius: 7px;
                padding: 5px 10px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#ToolbarBtn:hover {
                background-color: #E2E8F0;
            }
            QPushButton#ToolbarBtn:disabled {
                color: #94A3B8;
                background-color: #F8FAFC;
                border-color: #E2E8F0;
            }
            QPushButton#ToolbarBtn:checked {
                background-color: #EFF6FF;
                border-color: #2563EB;
                color: #1D4ED8;
            }
            QPushButton#DangerToolbarBtn {
                background-color: #FEF2F2;
                color: #DC2626;
                border: 1px solid #FECACA;
                border-radius: 7px;
                padding: 5px 10px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#DangerToolbarBtn:hover {
                background-color: #FEE2E2;
            }
            """
        )

    def _connect_signals(self) -> None:
        self._toolbar.color_selected.connect(self._on_color_selected)
        self._toolbar.brush_size_changed.connect(self._engine.set_brush_size)
        self._toolbar.eraser_size_changed.connect(self._engine.set_eraser_size)
        self._toolbar.undo_requested.connect(self._on_undo)
        self._toolbar.redo_requested.connect(self._on_redo)
        self._toolbar.save_png_requested.connect(self._on_save_png)
        self._toolbar.export_pdf_requested.connect(self._on_export_pdf)
        self._toolbar.clear_requested.connect(self._on_clear_prompt)
        self._toolbar.mirror_toggled.connect(self._on_mirror_toggled)

        # Mouse fallback for testing or quick touch-ups
        self._whiteboard.mouse_draw.connect(self._on_mouse_draw)
        self._whiteboard.mouse_release.connect(self._engine.reset_stroke)

    def _init_camera(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            self._camera_ok = False
            self._retry_cam_btn.setVisible(True)
            self._video_preview.show_error(
                "Webcam unavailable.\nCheck camera permissions or connection."
            )
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)

        self._cap = cap
        self._camera_ok = True
        self._retry_cam_btn.setVisible(False)

    def _process_frame(self) -> None:
        now = time.monotonic()
        dt = max(1e-4, now - self._last_frame_time)
        self._last_frame_time = now
        inst_fps = 1.0 / dt
        self._fps = inst_fps if self._fps == 0.0 else (0.85 * self._fps + 0.15 * inst_fps)
        self._fps_label.setText(f"{self._fps:.0f} FPS")

        if not self._camera_ok or self._cap is None:
            return

        ok, frame = self._cap.read()
        if not ok or frame is None:
            # Handle transient camera frame loss gracefully
            self._engine.reset_stroke()
            self._smoother.reset()
            self._gesture_sm.reset()
            self._hand_status.setText("Hand: Frame Dropped")
            return

        if self._mirror_mode:
            frame = cv2.flip(frame, 1)

        landmarks, annotated = self._tracker.process(frame, draw_landmarks=True)
        result = self._gesture_sm.update(landmarks, now=now)

        # Update hand detection status
        if landmarks is None:
            self._hand_status.setText("Hand: Not Detected")
            self._hand_status.setStyleSheet("font-size: 12px; font-weight: 600; color: #64748B;")
        else:
            self._hand_status.setText(f"Hand: Detected ({landmarks.handedness})")
            self._hand_status.setStyleSheet("font-size: 12px; font-weight: 600; color: #16A34A;")

        self._video_preview.update_frame(annotated)
        self._gesture_badge.set_gesture(result.gesture.value, result.clear_progress)

        # Prevent accidental strokes when switching gestures
        if result.gesture_changed:
            self._engine.reset_stroke()
            self._smoother.reset()

        cursor_pos = None
        if result.gesture == GestureType.DRAW and result.pointer_norm is not None:
            self._toolbar.clear_pinch_hover()
            raw_x = result.pointer_norm[0] * self._canvas.width
            raw_y = result.pointer_norm[1] * self._canvas.height
            sx, sy = self._smoother.update(raw_x, raw_y)
            self._engine.draw_to(sx, sy)
            cursor_pos = (sx, sy)
        elif result.gesture == GestureType.ERASE and result.eraser_center_norm is not None:
            self._toolbar.clear_pinch_hover()
            raw_x = result.eraser_center_norm[0] * self._canvas.width
            raw_y = result.eraser_center_norm[1] * self._canvas.height
            sx, sy = self._smoother.update(raw_x, raw_y)
            self._engine.erase_at(sx, sy)
            cursor_pos = (sx, sy)
        elif result.gesture == GestureType.SELECT and result.pinch_norm is not None:
            self._engine.reset_stroke()
            self._smoother.reset()
            self._toolbar.handle_pinch_norm(result.pinch_norm[0])
            cursor_pos = (
                int(result.pinch_norm[0] * self._canvas.width),
                int(result.pinch_norm[1] * self._canvas.height),
            )
        elif result.gesture == GestureType.CLEAR_CONFIRMED:
            self._toolbar.clear_pinch_hover()
            self._engine.reset_stroke()
            self._smoother.reset()
            self._canvas.clear(save_history=True)
        else:
            self._toolbar.clear_pinch_hover()
            self._engine.reset_stroke()
            if result.pointer_norm is not None:
                raw_x = result.pointer_norm[0] * self._canvas.width
                raw_y = result.pointer_norm[1] * self._canvas.height
                cursor_pos = self._smoother.update(raw_x, raw_y)
            else:
                self._smoother.reset()

        cursor_radius = (
            self._engine.eraser_size
            if result.gesture == GestureType.ERASE
            else self._engine.brush_size
        )
        self._refresh_whiteboard_display(
            cursor_pos=cursor_pos,
            cursor_mode=result.gesture.value,
            cursor_radius=cursor_radius,
        )

    def _refresh_whiteboard_display(
        self,
        cursor_pos=None,
        cursor_mode: str = "NO_HAND",
        cursor_radius: Optional[int] = None,
    ) -> None:
        self._whiteboard.update_canvas(
            self._canvas.buffer,
            cursor_pos=cursor_pos,
            cursor_mode=cursor_mode,
            cursor_hex=self._active_color.hex_code,
            cursor_radius=cursor_radius or self._engine.brush_size,
        )
        self._toolbar.set_undo_redo_enabled(
            self._canvas.can_undo(), self._canvas.can_redo()
        )

    def _on_color_selected(self, color_opt: config.ColorOption) -> None:
        self._active_color = color_opt
        self._engine.set_color(color_opt.bgr)
        self._color_indicator.set_color(color_opt.name, color_opt.hex_code)

    def _on_undo(self) -> None:
        self._engine.reset_stroke()
        if self._canvas.undo():
            self._refresh_whiteboard_display()

    def _on_redo(self) -> None:
        self._engine.reset_stroke()
        if self._canvas.redo():
            self._refresh_whiteboard_display()

    def _on_clear_prompt(self) -> None:
        reply = QMessageBox.question(
            self,
            "Clear Whiteboard",
            "Clear the entire whiteboard canvas?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self._engine.reset_stroke()
            self._canvas.clear(save_history=True)
            self._refresh_whiteboard_display()

    def _on_save_png(self) -> None:
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Save Whiteboard as PNG", "whiteboard.png", "PNG Images (*.png)"
        )
        if not filepath:
            return
        try:
            ExportManager.save_png(self._canvas.buffer, filepath)
            QMessageBox.information(self, "Saved", f"Drawing saved to:\n{filepath}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Error", f"Could not save PNG:\n{exc}")

    def _on_export_pdf(self) -> None:
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Export Whiteboard as PDF", "whiteboard.pdf", "PDF Documents (*.pdf)"
        )
        if not filepath:
            return
        try:
            ExportManager.export_pdf(self._canvas.buffer, filepath)
            QMessageBox.information(self, "Exported", f"Drawing exported to:\n{filepath}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Could not export PDF:\n{exc}")

    def _on_mirror_toggled(self, enabled: bool) -> None:
        self._mirror_mode = enabled

    def _on_mouse_draw(self, x: int, y: int) -> None:
        self._engine.draw_to(x, y)
        self._refresh_whiteboard_display()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._tracker.close()
        super().closeEvent(event)
