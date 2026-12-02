"""Digital whiteboard canvas buffer with undo/redo history management."""

from collections import deque
from typing import Deque, Tuple

import numpy as np

import config


class WhiteboardCanvas:
    """Manages the NumPy whiteboard image and undo/redo snapshot stacks."""

    def __init__(
        self,
        width: int = config.CANVAS_WIDTH,
        height: int = config.CANVAS_HEIGHT,
        bg_bgr: Tuple[int, int, int] = config.CANVAS_BG_BGR,
        max_history: int = config.MAX_HISTORY_STEPS,
    ) -> None:
        self.width = width
        self.height = height
        self.bg_bgr = bg_bgr
        self.max_history = max(1, max_history)

        self._buffer: np.ndarray = self._create_blank()
        self._undo_stack: Deque[np.ndarray] = deque(maxlen=self.max_history)
        self._redo_stack: Deque[np.ndarray] = deque(maxlen=self.max_history)

    def _create_blank(self) -> np.ndarray:
        canvas = np.empty((self.height, self.width, 3), dtype=np.uint8)
        canvas[:, :] = self.bg_bgr
        return canvas

    @property
    def buffer(self) -> np.ndarray:
        """Direct reference to the underlying BGR NumPy array for rendering."""
        return self._buffer

    def snapshot(self) -> np.ndarray:
        """Return a copy of the current canvas buffer."""
        return self._buffer.copy()

    def push_history(self) -> None:
        """Save current canvas state before a mutating stroke or clear."""
        self._undo_stack.append(self._buffer.copy())
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self) -> bool:
        """Restore the previous canvas snapshot."""
        if not self._undo_stack:
            return False
        self._redo_stack.append(self._buffer.copy())
        self._buffer = self._undo_stack.pop()
        return True

    def redo(self) -> bool:
        """Re-apply a previously undone canvas snapshot."""
        if not self._redo_stack:
            return False
        self._undo_stack.append(self._buffer.copy())
        self._buffer = self._redo_stack.pop()
        return True

    def clear(self, save_history: bool = True) -> None:
        """Clear the canvas back to the background color."""
        if save_history:
            # Only push if canvas actually has non-background pixels
            if not np.all(self._buffer == self.bg_bgr):
                self.push_history()
        self._buffer = self._create_blank()
