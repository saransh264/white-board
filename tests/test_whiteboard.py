"""Automated unit and integration tests for vision, drawing, export, and UI."""

import os
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from drawing import DrawingEngine, ExportManager, WhiteboardCanvas
from vision import CoordinateSmoother, GestureStateMachine, GestureType, HandLandmarks


def _make_landmarks(overrides: dict) -> HandLandmarks:
    """Create a synthetic 21-point normalized hand landmark set around wrist (0.5, 0.85)."""
    # Default: all fingers curled near palm
    pts: List[Tuple[float, float, float]] = [(0.5, 0.85, 0.0)] * 21
    # Wrist & MCPs
    pts[0] = (0.50, 0.85, 0.0)
    pts[2] = (0.42, 0.76, 0.0)
    pts[3] = (0.46, 0.72, 0.0)
    pts[4] = (0.50, 0.72, 0.0)  # thumb tip tucked near index MCP
    pts[5] = (0.45, 0.65, 0.0)
    pts[6] = (0.45, 0.72, 0.0)
    pts[8] = (0.45, 0.76, 0.0)  # index curled
    pts[9] = (0.50, 0.64, 0.0)
    pts[10] = (0.50, 0.72, 0.0)
    pts[12] = (0.50, 0.76, 0.0)  # middle curled
    pts[13] = (0.55, 0.65, 0.0)
    pts[14] = (0.55, 0.72, 0.0)
    pts[16] = (0.55, 0.76, 0.0)  # ring curled
    pts[17] = (0.60, 0.68, 0.0)
    pts[18] = (0.60, 0.74, 0.0)
    pts[20] = (0.60, 0.78, 0.0)  # pinky curled

    for idx, val in overrides.items():
        pts[idx] = val

    pixels = [(int(x * 640), int(y * 480)) for x, y, _ in pts]
    return HandLandmarks(normalized=pts, pixels=pixels, handedness="Right")


def test_coordinate_smoother_reduces_jitter_and_resets():
    smoother = CoordinateSmoother(alpha_min=0.3, alpha_max=0.8, speed_threshold=50.0)
    p1 = smoother.update(100.0, 100.0)
    assert p1 == (100, 100)

    p2 = smoother.update(110.0, 100.0)
    assert 100 < p2[0] < 110

    smoother.reset()
    p3 = smoother.update(300.0, 300.0)
    assert p3 == (300, 300)


def test_gesture_state_machine_transitions():
    sm = GestureStateMachine(stability_frames=2, clear_hold_seconds=0.5)

    # Index UP -> DRAW
    draw_lm = _make_landmarks({8: (0.45, 0.35, 0.0)})
    sm.update(draw_lm, now=1.0)
    res = sm.update(draw_lm, now=1.05)
    assert res.gesture == GestureType.DRAW

    # Index + Middle UP -> ERASE
    erase_lm = _make_landmarks({8: (0.45, 0.35, 0.0), 12: (0.50, 0.34, 0.0)})
    sm.update(erase_lm, now=1.10)
    res = sm.update(erase_lm, now=1.15)
    assert res.gesture == GestureType.ERASE
    assert res.gesture_changed is True

    # Open Palm -> PAUSE
    palm_lm = _make_landmarks({
        8: (0.45, 0.35, 0.0),
        12: (0.50, 0.33, 0.0),
        16: (0.55, 0.36, 0.0),
        20: (0.60, 0.40, 0.0),
    })
    sm.update(palm_lm, now=1.20)
    res = sm.update(palm_lm, now=1.25)
    assert res.gesture == GestureType.PAUSE

    # Thumb + Index Pinch -> SELECT
    pinch_lm = _make_landmarks({
        4: (0.44, 0.48, 0.0),
        8: (0.45, 0.49, 0.0),
        12: (0.50, 0.36, 0.0),
    })
    sm.update(pinch_lm, now=1.30)
    res = sm.update(pinch_lm, now=1.35)
    assert res.gesture == GestureType.SELECT

    # Closed Fist -> CLEAR_HOLD then CLEAR_CONFIRMED
    fist_lm = _make_landmarks({})
    sm.update(fist_lm, now=2.0)
    res_hold = sm.update(fist_lm, now=2.1)
    assert res_hold.gesture == GestureType.CLEAR_HOLD
    res_confirm = sm.update(fist_lm, now=2.7)
    assert res_confirm.gesture == GestureType.CLEAR_CONFIRMED

    # No Hand -> NO_HAND
    res_none = sm.update(None, now=2.8)
    assert res_none.gesture == GestureType.NO_HAND


def test_canvas_drawing_eraser_undo_redo_and_export():
    canvas = WhiteboardCanvas(width=320, height=240)
    engine = DrawingEngine(canvas, color_bgr=(0, 0, 0), brush_size=6, eraser_size=24)

    # Draw a long fast stroke (tests interpolation)
    engine.draw_to(20, 20)
    engine.draw_to(200, 20)
    engine.reset_stroke()

    # Verify stroke pixels exist near midpoint (110, 20)
    assert np.any(canvas.buffer[20, 110] != 255)
    assert canvas.can_undo()

    # Erase around midpoint
    engine.erase_at(110, 20)
    engine.reset_stroke()
    assert np.all(canvas.buffer[20, 110] == 255)
    # Endpoints remain untouched
    assert np.any(canvas.buffer[20, 25] != 255)

    # Undo erase -> midpoint restored
    assert canvas.undo()
    assert np.any(canvas.buffer[20, 110] != 255)

    # Redo erase -> midpoint erased again
    assert canvas.redo()
    assert np.all(canvas.buffer[20, 110] == 255)

    # PNG and PDF export
    with tempfile.TemporaryDirectory() as tmpdir:
        png_path = ExportManager.save_png(canvas.buffer, os.path.join(tmpdir, "test.png"))
        pdf_path = ExportManager.export_pdf(canvas.buffer, os.path.join(tmpdir, "test.pdf"))
        assert png_path.exists() and png_path.stat().st_size > 0
        assert pdf_path.exists() and pdf_path.stat().st_size > 0


def test_mainwindow_headless_instantiation():
    """Verify PyQt5 MainWindow initializes cleanly even without a physical webcam."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication
    from interface import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(camera_index=99)  # non-existent camera index tests graceful fallback
    assert window is not None
    window.close()
    app.quit()
