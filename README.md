# AI-Powered Virtual Gesture Whiteboard

A real-time, touchless virtual whiteboard powered by OpenCV, MediaPipe Hands, NumPy, Pillow, and PyQt5. Write, draw, erase, switch colors, and export your work using only hand gestures in front of a standard webcam.

## Features

- **Real-Time Hand Tracking**: 21-point 3D/2D hand landmark detection via MediaPipe Hands.
- **Stabilized Gesture State Machine**: Temporal hysteresis prevents accidental mode switching during fast hand transitions.
- **Smooth Air Writing**: Speed-adaptive EMA coordinate smoothing and stroke interpolation eliminate jitter and gaps.
- **Two-Finger Eraser**: Precision circular erasing underneath the moving index and middle fingertips with adjustable size.
- **Hands-Free Toolbar Selection**: Pinch thumb and index finger to hover and dwell-select colors and tools from the floating toolbar.
- **Safe Canvas Clear**: Closed-fist hold confirmation timer (1.6s) prevents accidental clears, plus an interactive confirmation prompt on the Clear button.
- **Undo / Redo & Export**: Multi-step undo/redo history, lossless PNG saving, and single-page PDF export via Pillow.
- **Mirrored Camera Mode & Live Telemetry**: Toggleable webcam mirroring, live FPS counter, hand detection status, and graceful camera error handling.

## Project Structure

```text
virtual-whiteboard/
├── main.py
├── requirements.txt
├── README.md
├── config.py
├── vision/
│   ├── __init__.py
│   ├── hand_tracking.py
│   ├── gesture_recognition.py
│   └── coordinate_smoothing.py
├── drawing/
│   ├── __init__.py
│   ├── canvas.py
│   ├── drawing_engine.py
│   └── export_manager.py
├── interface/
│   ├── __init__.py
│   ├── main_window.py
│   ├── toolbar.py
│   └── components.py
├── tests/
│   └── test_whiteboard.py
└── assets/
```

## Installation

1. **Ensure Python 3.10–3.12 is installed** (MediaPipe Hands requires Python 3.10–3.12).
2. **Navigate to the project directory**:
   ```bash
   cd virtual-whiteboard
   ```
3. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

```bash
python main.py
```

## Gesture Reference Guide

| Gesture | Hand Pose | Action |
| :--- | :--- | :--- |
| **Write / Draw** | Index finger **UP** (other fingers curled) | Draws smooth continuous strokes following the index fingertip |
| **Erase** | Index + Middle fingers **UP** (ring & pinky curled) | Erases only the region underneath the moving fingertips |
| **Pause** | **Open Palm** (3+ fingers extended) | Moves the cursor without drawing or erasing |
| **Toolbar Select** | **Thumb + Index Pinch** | Moves across the floating toolbar; dwell briefly (~0.45s) to select color/tool |
| **Clear Canvas** | **Closed Fist** (hold for ~1.6s) | Fills the confirmation bar and clears the canvas |
| **No Hand** | Hand removed from camera frame | Stops drawing immediately and resets stroke state |

## Troubleshooting

- **"Webcam unavailable" on startup**:
  - Close other apps using the webcam (Zoom, Teams, Discord, OBS).
  - Check OS camera privacy permissions (Windows Settings → Privacy & Security → Camera).
  - Click **Reconnect Camera** in the sidebar after resolving permissions.
- **MediaPipe import error**:
  - Verify you are using Python 3.10, 3.11, or 3.12 (`python --version`) and `mediapipe<0.10.30`.
- **Jittery strokes or missed gestures**:
  - Ensure even, front-facing lighting and keep your hand 40–80 cm from the webcam.
  - Keep your palm facing the camera so all 21 landmarks remain visible.
