"""Still-portrait fallback: shown for Off/Unavailable and when the live renderer
degrades. It is a real picture with the honest state on it, never black."""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ..params import FaceParams


class StillRenderer:
    def __init__(self, portrait: np.ndarray):
        self.portrait = Image.fromarray(np.asarray(portrait, np.uint8), "RGB")
        self.width, self.height = self.portrait.size
        s = self.height / 720
        try:
            self._font = ImageFont.load_default(size=int(26 * s))
        except TypeError:
            self._font = ImageFont.load_default()
        self.s = s
        self._cache: dict[str | None, np.ndarray] = {}

    @classmethod
    def from_renderer(cls, renderer) -> "StillRenderer":
        return cls(renderer.render(FaceParams()))

    def render(self, p: FaceParams, badge: str | None = None) -> np.ndarray:
        if badge not in self._cache:
            img = self.portrait.copy()
            if badge:
                d = ImageDraw.Draw(img)
                s = self.s
                x0, y0 = 24 * s, self.height - 70 * s
                d.rounded_rectangle([x0, y0, x0 + (22 + 14 * len(badge)) * s, y0 + 46 * s], radius=int(10 * s), fill=(20, 20, 24))
                d.text((x0 + 14 * s, y0 + 9 * s), badge, fill=(240, 200, 120), font=self._font)
            self._cache = {badge: np.asarray(img)}
        return self._cache[badge]

    def close(self) -> None:
        self._cache.clear()
