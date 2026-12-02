"""Central configuration for the AI-Powered Virtual Gesture Whiteboard."""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ColorOption:
    """Represents a selectable pen color in the whiteboard palette."""

    name: str
    hex_code: str
    bgr: Tuple[int, int, int]


# Default camera settings
DEFAULT_CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
CAMERA_FPS: int = 30
DEFAULT_MIRROR_MODE: bool = True

# Default canvas settings (internal drawing resolution)
CANVAS_WIDTH: int = 1280
CANVAS_HEIGHT: int = 720
CANVAS_BG_BGR: Tuple[int, int, int] = (255, 255, 255)

# MediaPipe Hands settings
MAX_NUM_HANDS: int = 1
MIN_DETECTION_CONFIDENCE: float = 0.7
MIN_TRACKING_CONFIDENCE: float = 0.7

# Coordinate smoothing & sensitivity settings
EMA_ALPHA_MIN: float = 0.45
EMA_ALPHA_MAX: float = 0.85
SPEED_THRESHOLD_PX: float = 65.0
POINTER_DEADZONE_PX: float = 3.0

# Gesture state machine stabilization
GESTURE_STABILITY_FRAMES: int = 4
CLEAR_HOLD_SECONDS: float = 1.6
PINCH_DISTANCE_THRESHOLD: float = 0.055  # Normalized landmark distance

# Brush and eraser defaults
DEFAULT_BRUSH_SIZE: int = 4
MIN_BRUSH_SIZE: int = 2
MAX_BRUSH_SIZE: int = 32

DEFAULT_ERASER_SIZE: int = 36
MIN_ERASER_SIZE: int = 14
MAX_ERASER_SIZE: int = 96

# Undo/Redo history limit
MAX_HISTORY_STEPS: int = 30

# Selectable color palette (BGR for OpenCV, hex for PyQt UI)
PEN_COLORS: Tuple[ColorOption, ...] = (
    ColorOption("Black", "#111827", (17, 24, 39)),
    ColorOption("Blue", "#2563EB", (235, 99, 37)),
    ColorOption("Red", "#DC2626", (38, 38, 220)),
    ColorOption("Green", "#16A34A", (74, 163, 22)),
    ColorOption("Orange", "#EA580C", (12, 88, 234)),
    ColorOption("Purple", "#9333EA", (234, 51, 147)),
)

# Gesture display labels and colors for UI status badge
GESTURE_META: Dict[str, Tuple[str, str]] = {
    "DRAW": ("Writing Mode", "#2563EB"),
    "ERASE": ("Eraser Mode", "#EA580C"),
    "PAUSE": ("Paused (Open Palm)", "#64748B"),
    "SELECT": ("Toolbar Select (Pinch)", "#9333EA"),
    "CLEAR_HOLD": ("Hold Fist to Clear...", "#DC2626"),
    "CLEAR_CONFIRMED": ("Canvas Cleared", "#DC2626"),
    "NO_HAND": ("No Hand Detected", "#94A3B8"),
}

# UI Timer interval (~30-33 FPS target for smooth webcam + canvas updates)
FRAME_INTERVAL_MS: int = 30
