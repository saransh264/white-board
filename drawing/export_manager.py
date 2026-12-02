"""Image and PDF export utilities using Pillow."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


class ExportManager:
    """Exports the whiteboard NumPy buffer to PNG or PDF files."""

    @staticmethod
    def _to_rgb_pil(canvas_bgr: np.ndarray) -> Image.Image:
        rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    @classmethod
    def save_png(cls, canvas_bgr: np.ndarray, filepath: str) -> Path:
        """Save the whiteboard canvas as a lossless PNG image."""
        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        image = cls._to_rgb_pil(canvas_bgr)
        image.save(str(target), format="PNG")
        return target

    @classmethod
    def export_pdf(cls, canvas_bgr: np.ndarray, filepath: str) -> Path:
        """Export the whiteboard canvas as a single-page PDF document."""
        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        image = cls._to_rgb_pil(canvas_bgr).convert("RGB")
        image.save(str(target), format="PDF", resolution=150.0)
        return target
