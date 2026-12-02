"""Smooth stroke rendering, interpolation, and eraser engine."""

import math
from typing import Optional, Tuple

import cv2

import config
from drawing.canvas import WhiteboardCanvas


class DrawingEngine:
    """Draws anti-aliased strokes and performs interpolated erasing on WhiteboardCanvas."""

    def __init__(
        self,
        canvas: WhiteboardCanvas,
        color_bgr: Tuple[int, int, int] = config.PEN_COLORS[0].bgr,
        brush_size: int = config.DEFAULT_BRUSH_SIZE,
        eraser_size: int = config.DEFAULT_ERASER_SIZE,
    ) -> None:
        self.canvas = canvas
        self.color_bgr = color_bgr
        self.brush_size = brush_size
        self.eraser_size = eraser_size

        self._last_point: Optional[Tuple[int, int]] = None
        self._active_mode: Optional[str] = None  # "DRAW" | "ERASE" | None

    def set_color(self, color_bgr: Tuple[int, int, int]) -> None:
        self.color_bgr = color_bgr

    def set_brush_size(self, size: int) -> None:
        self.brush_size = max(config.MIN_BRUSH_SIZE, min(config.MAX_BRUSH_SIZE, int(size)))

    def set_eraser_size(self, size: int) -> None:
        self.eraser_size = max(config.MIN_ERASER_SIZE, min(config.MAX_ERASER_SIZE, int(size)))

    def reset_stroke(self) -> None:
        """End any active stroke so the next point does not connect to the old one."""
        self._last_point = None
        self._active_mode = None

    def _clamp_point(self, x: int, y: int) -> Tuple[int, int]:
        cx = max(0, min(self.canvas.width - 1, int(x)))
        cy = max(0, min(self.canvas.height - 1, int(y)))
        return cx, cy

    def _begin_if_needed(self, mode: str) -> None:
        if self._active_mode != mode:
            self.canvas.push_history()
            self._active_mode = mode
            self._last_point = None

    def draw_to(self, x: int, y: int) -> None:
        """Draw a smooth anti-aliased stroke from the previous point to (x, y)."""
        self._begin_if_needed("DRAW")
        pt = self._clamp_point(x, y)
        buf = self.canvas.buffer

        if self._last_point is None:
            cv2.circle(
                buf,
                pt,
                max(1, self.brush_size // 2),
                self.color_bgr,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
            self._last_point = pt
            return

        x0, y0 = self._last_point
        x1, y1 = pt
        dist = math.hypot(x1 - x0, y1 - y0)

        # Interpolate intermediate circles/segments for fast movement
        if dist > max(2.0, self.brush_size * 0.5):
            steps = int(math.ceil(dist / max(1.0, self.brush_size * 0.35)))
            prev = (x0, y0)
            for i in range(1, steps + 1):
                t = i / steps
                ix = int(round(x0 + (x1 - x0) * t))
                iy = int(round(y0 + (y1 - y0) * t))
                cv2.line(buf, prev, (ix, iy), self.color_bgr, self.brush_size, cv2.LINE_AA)
                prev = (ix, iy)
        else:
            cv2.line(buf, (x0, y0), (x1, y1), self.color_bgr, self.brush_size, cv2.LINE_AA)

        self._last_point = pt

    def erase_at(self, x: int, y: int) -> None:
        """Erase only the circular region underneath the moving fingertips."""
        self._begin_if_needed("ERASE")
        pt = self._clamp_point(x, y)
        buf = self.canvas.buffer
        bg = self.canvas.bg_bgr
        radius = max(4, self.eraser_size // 2)

        if self._last_point is None:
            cv2.circle(buf, pt, radius, bg, thickness=-1, lineType=cv2.LINE_AA)
            self._last_point = pt
            return

        x0, y0 = self._last_point
        x1, y1 = pt
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(dist / max(2.0, radius * 0.4))))

        for i in range(1, steps + 1):
            t = i / steps
            ix = int(round(x0 + (x1 - x0) * t))
            iy = int(round(y0 + (y1 - y0) * t))
            cv2.circle(buf, (ix, iy), radius, bg, thickness=-1, lineType=cv2.LINE_AA)

        self._last_point = pt
