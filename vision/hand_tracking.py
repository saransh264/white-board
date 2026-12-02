"""MediaPipe Hands wrapper for real-time hand landmark detection."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

import config


@dataclass
class HandLandmarks:
    """Container for normalized and pixel-space landmarks of a single hand."""

    normalized: List[Tuple[float, float, float]]
    pixels: List[Tuple[int, int]]
    handedness: str = "Right"


class HandTracker:
    """Detects a hand and extracts 21 3D/2D landmarks using MediaPipe Hands."""

    def __init__(
        self,
        max_num_hands: int = config.MAX_NUM_HANDS,
        min_detection_confidence: float = config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(
        self,
        bgr_frame: np.ndarray,
        draw_landmarks: bool = True,
    ) -> Tuple[Optional[HandLandmarks], np.ndarray]:
        """Process a BGR webcam frame and return detected landmarks + annotated frame."""
        annotated = bgr_frame.copy()
        height, width = bgr_frame.shape[:2]

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self._hands.process(rgb_frame)

        if not results.multi_hand_landmarks:
            return None, annotated

        hand_lms = results.multi_hand_landmarks[0]
        handedness = "Right"
        if results.multi_handedness:
            handedness = results.multi_handedness[0].classification[0].label

        normalized: List[Tuple[float, float, float]] = []
        pixels: List[Tuple[int, int]] = []
        for lm in hand_lms.landmark:
            normalized.append((lm.x, lm.y, lm.z))
            px = int(min(max(lm.x * width, 0), width - 1))
            py = int(min(max(lm.y * height, 0), height - 1))
            pixels.append((px, py))

        if draw_landmarks:
            self._mp_draw.draw_landmarks(
                annotated,
                hand_lms,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_styles.get_default_hand_landmarks_style(),
                self._mp_styles.get_default_hand_connections_style(),
            )

        return HandLandmarks(normalized=normalized, pixels=pixels, handedness=handedness), annotated

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None
