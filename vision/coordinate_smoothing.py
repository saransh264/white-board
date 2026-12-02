"""Adaptive coordinate smoothing to reduce webcam landmark jitter."""

import math
from typing import Optional, Tuple

import config


class CoordinateSmoother:
    """Speed-adaptive exponential moving average (EMA) filter for 2D points.

    Low speeds use a smaller alpha for smooth handwriting without jitter;
    high speeds increase alpha so fast strokes stay responsive without lag.
    """

    def __init__(
        self,
        alpha_min: float = config.EMA_ALPHA_MIN,
        alpha_max: float = config.EMA_ALPHA_MAX,
        speed_threshold: float = config.SPEED_THRESHOLD_PX,
        deadzone_px: float = config.POINTER_DEADZONE_PX,
    ) -> None:
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.speed_threshold = max(1.0, speed_threshold)
        self.deadzone_px = max(0.0, deadzone_px)
        self._last_point: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        """Clear filter history when a stroke ends or hand disappears."""
        self._last_point = None

    def update(self, x: float, y: float) -> Tuple[int, int]:
        """Filter a raw (x, y) coordinate and return smoothed integer pixels."""
        if self._last_point is None:
            self._last_point = (float(x), float(y))
            return int(round(x)), int(round(y))

        prev_x, prev_y = self._last_point
        distance = math.hypot(x - prev_x, y - prev_y)

        # Ignore micro-tremors smaller than the deadzone to reduce sensitivity
        if distance < self.deadzone_px:
            return int(round(prev_x)), int(round(prev_y))

        # Scale alpha linearly with pointer speed between alpha_min and alpha_max
        ratio = min(1.0, distance / self.speed_threshold)
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * ratio

        smooth_x = alpha * x + (1.0 - alpha) * prev_x
        smooth_y = alpha * y + (1.0 - alpha) * prev_y
        self._last_point = (smooth_x, smooth_y)
        return int(round(smooth_x)), int(round(smooth_y))
