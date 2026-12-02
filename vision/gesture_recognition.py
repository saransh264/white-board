"""Gesture recognition and stabilized state machine using MediaPipe landmarks."""

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import List, Optional, Tuple

import config
from vision.hand_tracking import HandLandmarks


class GestureType(str, Enum):
    """Supported whiteboard control gestures."""

    NO_HAND = "NO_HAND"
    DRAW = "DRAW"
    ERASE = "ERASE"
    PAUSE = "PAUSE"
    SELECT = "SELECT"
    CLEAR_HOLD = "CLEAR_HOLD"
    CLEAR_CONFIRMED = "CLEAR_CONFIRMED"


@dataclass
class GestureResult:
    """Stabilized gesture state and key interaction points."""

    gesture: GestureType
    pointer_norm: Optional[Tuple[float, float]] = None
    eraser_center_norm: Optional[Tuple[float, float]] = None
    pinch_norm: Optional[Tuple[float, float]] = None
    clear_progress: float = 0.0
    gesture_changed: bool = False


def _dist2d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class GestureStateMachine:
    """Classifies hand landmarks into gestures with temporal hysteresis.

    Prevents accidental mode switching during fast transitions and requires a
    sustained closed-fist hold before confirming canvas clear.
    """

    def __init__(
        self,
        stability_frames: int = config.GESTURE_STABILITY_FRAMES,
        clear_hold_seconds: float = config.CLEAR_HOLD_SECONDS,
    ) -> None:
        self.stability_frames = max(1, stability_frames)
        self.clear_hold_seconds = max(0.3, clear_hold_seconds)

        self._current_gesture: GestureType = GestureType.NO_HAND
        self._candidate_gesture: GestureType = GestureType.NO_HAND
        self._candidate_count: int = 0
        self._clear_start_time: Optional[float] = None
        self._clear_triggered: bool = False

    def reset(self) -> None:
        """Reset all state machine counters."""
        self._current_gesture = GestureType.NO_HAND
        self._candidate_gesture = GestureType.NO_HAND
        self._candidate_count = 0
        self._clear_start_time = None
        self._clear_triggered = False

    @staticmethod
    def _finger_states(norm: List[Tuple[float, float, float]]) -> Tuple[bool, bool, bool, bool, bool]:
        """Return (thumb_up, index_up, middle_up, ring_up, pinky_up)."""
        wrist = norm[0]

        def is_finger_extended(tip_idx: int, pip_idx: int) -> bool:
            tip_dist = _dist2d(wrist, norm[tip_idx])
            pip_dist = _dist2d(wrist, norm[pip_idx])
            return tip_dist > pip_dist * 1.10

        index_up = is_finger_extended(8, 6)
        middle_up = is_finger_extended(12, 10)
        ring_up = is_finger_extended(16, 14)
        pinky_up = is_finger_extended(20, 18)

        # Thumb extension: distance from thumb tip (4) to pinky MCP (17) vs thumb IP (3) to pinky MCP
        thumb_tip_dist = _dist2d(norm[4], norm[17])
        thumb_ip_dist = _dist2d(norm[3], norm[17])
        thumb_up = thumb_tip_dist > thumb_ip_dist * 1.15

        return thumb_up, index_up, middle_up, ring_up, pinky_up

    @staticmethod
    def _classify_raw(landmarks: HandLandmarks) -> GestureType:
        """Classify single-frame landmarks into a raw GestureType."""
        norm = landmarks.normalized
        palm_size = max(_dist2d(norm[0], norm[9]), 1e-4)

        thumb_up, index_up, middle_up, ring_up, pinky_up = GestureStateMachine._finger_states(norm)

        # 1. Pinch (Thumb tip 4 + Index tip 8 close together, index not curled into palm)
        pinch_dist = _dist2d(norm[4], norm[8])
        index_reach = _dist2d(norm[8], norm[5])
        if (
            (pinch_dist < config.PINCH_DISTANCE_THRESHOLD or pinch_dist < 0.36 * palm_size)
            and index_reach > 0.42 * palm_size
            and not (not middle_up and not ring_up and not pinky_up and index_reach < 0.55 * palm_size)
        ):
            return GestureType.SELECT

        # 2. Closed Fist (all four fingers curled)
        if not index_up and not middle_up and not ring_up and not pinky_up:
            return GestureType.CLEAR_HOLD

        # 3. Open Palm (pause drawing) - 3 or more fingers extended including ring/pinky
        if index_up and middle_up and (ring_up or pinky_up):
            return GestureType.PAUSE

        # 4. Index + Middle UP (Eraser mode)
        if index_up and middle_up and not ring_up and not pinky_up:
            return GestureType.ERASE

        # 5. Index UP only (Writing mode)
        if index_up and not middle_up and not ring_up and not pinky_up:
            return GestureType.DRAW

        # Fallback: pause to prevent accidental strokes on ambiguous hand poses
        return GestureType.PAUSE

    def update(self, landmarks: Optional[HandLandmarks], now: Optional[float] = None) -> GestureResult:
        """Advance state machine with current frame landmarks and return GestureResult."""
        current_time = time.monotonic() if now is None else now
        prev_gesture = self._current_gesture

        if landmarks is None:
            self.reset()
            return GestureResult(
                gesture=GestureType.NO_HAND,
                gesture_changed=(prev_gesture != GestureType.NO_HAND),
            )

        raw = self._classify_raw(landmarks)

        # Temporal hysteresis: require N consecutive frames of a new gesture
        if raw != self._current_gesture:
            if raw == self._candidate_gesture:
                self._candidate_count += 1
            else:
                self._candidate_gesture = raw
                self._candidate_count = 1

            if self._candidate_count >= self.stability_frames:
                self._current_gesture = raw
                self._candidate_count = 0
                if raw != GestureType.CLEAR_HOLD:
                    self._clear_start_time = None
                    self._clear_triggered = False
        else:
            self._candidate_gesture = raw
            self._candidate_count = 0

        # Handle closed-fist clear hold timer
        clear_progress = 0.0
        effective_gesture = self._current_gesture
        if self._current_gesture == GestureType.CLEAR_HOLD:
            if self._clear_start_time is None:
                self._clear_start_time = current_time
                self._clear_triggered = False
            elapsed = current_time - self._clear_start_time
            clear_progress = min(1.0, elapsed / self.clear_hold_seconds)
            if elapsed >= self.clear_hold_seconds and not self._clear_triggered:
                self._clear_triggered = True
                effective_gesture = GestureType.CLEAR_CONFIRMED
        else:
            self._clear_start_time = None
            self._clear_triggered = False

        norm = landmarks.normalized
        index_tip = (norm[8][0], norm[8][1])
        middle_tip = (norm[12][0], norm[12][1])
        thumb_tip = (norm[4][0], norm[4][1])

        eraser_center = (
            (index_tip[0] + middle_tip[0]) * 0.5,
            (index_tip[1] + middle_tip[1]) * 0.5,
        )
        pinch_center = (
            (thumb_tip[0] + index_tip[0]) * 0.5,
            (thumb_tip[1] + index_tip[1]) * 0.5,
        )

        return GestureResult(
            gesture=effective_gesture,
            pointer_norm=index_tip,
            eraser_center_norm=eraser_center,
            pinch_norm=pinch_center,
            clear_progress=clear_progress,
            gesture_changed=(effective_gesture != prev_gesture),
        )
