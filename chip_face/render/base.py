from __future__ import annotations
from typing import Protocol
import numpy as np
from ..params import FaceParams


class Renderer(Protocol):
    width: int
    height: int

    def render(self, p: FaceParams, badge: str | None = None) -> np.ndarray:
        """Return an HxWx3 uint8 RGB frame for these parameters."""

    def mouth_roi(self, p: FaceParams) -> tuple[int, int, int, int]:
        """Pixel box (x0, y0, x1, y1) around the mouth, for pixel-level sync checks."""

    def close(self) -> None: ...
