"""Floating whiteboard toolbar with mouse and pinch-gesture selection support."""

import time
from typing import Dict, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

import config


class FloatingToolbar(QFrame):
    """Modern floating toolbar supporting both click and pinch-gesture interaction."""

    color_selected = pyqtSignal(object)  # emits config.ColorOption
    brush_size_changed = pyqtSignal(int)
    eraser_size_changed = pyqtSignal(int)
    undo_requested = pyqtSignal()
    redo_requested = pyqtSignal()
    save_png_requested = pyqtSignal()
    export_pdf_requested = pyqtSignal()
    clear_requested = pyqtSignal()
    mirror_toggled = pyqtSignal(bool)

    DWELL_TRIGGER_SECONDS: float = 0.45

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("FloatingToolbar")
        self._color_buttons: Dict[str, QPushButton] = {}
        self._interactive_targets: Dict[str, QPushButton] = {}
        self._active_color_name: str = config.PEN_COLORS[0].name

        # Pinch dwell state for hands-free toolbar selection
        self._hovered_key: Optional[str] = None
        self._hover_start_time: float = 0.0
        self._triggered_current_pinch: bool = False

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)

        # Color swatches
        for color_opt in config.PEN_COLORS:
            btn = QPushButton()
            btn.setFixedSize(26, 26)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(f"Pen: {color_opt.name}")
            btn.clicked.connect(lambda _checked=False, opt=color_opt: self._select_color(opt))
            self._color_buttons[color_opt.name] = btn
            self._interactive_targets[f"color:{color_opt.name}"] = btn
            layout.addWidget(btn)

        self._refresh_color_styles()
        layout.addWidget(self._divider())

        # Brush size slider
        brush_lbl = QLabel("Brush")
        brush_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #334155;")
        self._brush_val = QLabel(f"{config.DEFAULT_BRUSH_SIZE}px")
        self._brush_val.setFixedWidth(32)
        self._brush_val.setStyleSheet("font-size: 11px; color: #64748B;")

        self._brush_slider = QSlider(Qt.Horizontal)
        self._brush_slider.setRange(config.MIN_BRUSH_SIZE, config.MAX_BRUSH_SIZE)
        self._brush_slider.setValue(config.DEFAULT_BRUSH_SIZE)
        self._brush_slider.setFixedWidth(80)
        self._brush_slider.valueChanged.connect(self._on_brush_changed)

        layout.addWidget(brush_lbl)
        layout.addWidget(self._brush_slider)
        layout.addWidget(self._brush_val)

        # Eraser size slider
        eraser_lbl = QLabel("Eraser")
        eraser_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #334155;")
        self._eraser_val = QLabel(f"{config.DEFAULT_ERASER_SIZE}px")
        self._eraser_val.setFixedWidth(34)
        self._eraser_val.setStyleSheet("font-size: 11px; color: #64748B;")

        self._eraser_slider = QSlider(Qt.Horizontal)
        self._eraser_slider.setRange(config.MIN_ERASER_SIZE, config.MAX_ERASER_SIZE)
        self._eraser_slider.setValue(config.DEFAULT_ERASER_SIZE)
        self._eraser_slider.setFixedWidth(80)
        self._eraser_slider.valueChanged.connect(self._on_eraser_changed)

        layout.addWidget(eraser_lbl)
        layout.addWidget(self._eraser_slider)
        layout.addWidget(self._eraser_val)
        layout.addWidget(self._divider())

        # Action buttons
        self._btn_undo = self._make_action_btn("Undo", "action:undo", self.undo_requested.emit)
        self._btn_redo = self._make_action_btn("Redo", "action:redo", self.redo_requested.emit)
        self._btn_save = self._make_action_btn("Save PNG", "action:save", self.save_png_requested.emit)
        self._btn_pdf = self._make_action_btn("Export PDF", "action:pdf", self.export_pdf_requested.emit)
        self._btn_clear = self._make_action_btn("Clear", "action:clear", self.clear_requested.emit, danger=True)

        self._btn_mirror = QPushButton("Mirror: ON")
        self._btn_mirror.setCheckable(True)
        self._btn_mirror.setChecked(config.DEFAULT_MIRROR_MODE)
        self._btn_mirror.setCursor(Qt.PointingHandCursor)
        self._btn_mirror.setObjectName("ToolbarBtn")
        self._btn_mirror.toggled.connect(self._on_mirror_toggled)
        self._interactive_targets["action:mirror"] = self._btn_mirror

        for btn in (
            self._btn_undo,
            self._btn_redo,
            self._btn_save,
            self._btn_pdf,
            self._btn_clear,
            self._btn_mirror,
        ):
            layout.addWidget(btn)

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.VLine)
        line.setStyleSheet("color: #E2E8F0;")
        return line

    def _make_action_btn(self, text: str, key: str, callback, danger: bool = False) -> QPushButton:
        btn = QPushButton(text)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setObjectName("DangerToolbarBtn" if danger else "ToolbarBtn")
        btn.clicked.connect(callback)
        self._interactive_targets[key] = btn
        return btn

    def _select_color(self, color_opt: config.ColorOption) -> None:
        self._active_color_name = color_opt.name
        self._refresh_color_styles()
        self.color_selected.emit(color_opt)

    def _refresh_color_styles(self, hovered_key: Optional[str] = None) -> None:
        for opt in config.PEN_COLORS:
            btn = self._color_buttons[opt.name]
            is_active = opt.name == self._active_color_name
            is_hovered = hovered_key == f"color:{opt.name}"
            border = "3px solid #0F172A" if is_active else ("3px solid #9333EA" if is_hovered else "1px solid #CBD5E1")
            btn.setStyleSheet(
                f"background-color: {opt.hex_code}; border-radius: 13px; border: {border};"
            )

    def _on_brush_changed(self, value: int) -> None:
        self._brush_val.setText(f"{value}px")
        self.brush_size_changed.emit(value)

    def _on_eraser_changed(self, value: int) -> None:
        self._eraser_val.setText(f"{value}px")
        self.eraser_size_changed.emit(value)

    def _on_mirror_toggled(self, checked: bool) -> None:
        self._btn_mirror.setText("Mirror: ON" if checked else "Mirror: OFF")
        self.mirror_toggled.emit(checked)

    def set_undo_redo_enabled(self, can_undo: bool, can_redo: bool) -> None:
        self._btn_undo.setEnabled(can_undo)
        self._btn_redo.setEnabled(can_redo)

    def handle_pinch_norm(self, norm_x: float) -> Optional[str]:
        """Map normalized horizontal pinch position (0..1) across toolbar items.

        Dwells briefly over a button to trigger it hands-free, and returns the
        highlighted target name for status feedback.
        """
        keys = list(self._interactive_targets.keys())
        if not keys:
            return None

        idx = min(len(keys) - 1, max(0, int(norm_x * len(keys))))
        key = keys[idx]
        now = time.monotonic()

        if key != self._hovered_key:
            self._hovered_key = key
            self._hover_start_time = now
            self._triggered_current_pinch = False
            self._refresh_color_styles(hovered_key=key)
            return key

        if not self._triggered_current_pinch and (now - self._hover_start_time) >= self.DWELL_TRIGGER_SECONDS:
            self._triggered_current_pinch = True
            btn = self._interactive_targets[key]
            if btn.isEnabled():
                btn.click()
        return key

    def clear_pinch_hover(self) -> None:
        if self._hovered_key is not None:
            self._hovered_key = None
            self._triggered_current_pinch = False
            self._refresh_color_styles(hovered_key=None)
