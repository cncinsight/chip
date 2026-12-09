"""Procedural 2D renderer: a stylized CHIP (male machinist) drawn from FaceParams.

Not photoreal. It exists so the whole pipeline (gesture brain -> frames ->
WebRTC -> diagnostics) can be run and measured on any CPU, and as a test
double for the photoreal renderer. Identity (palette, geometry) is fixed, so
any drift in output can only come from the parameters.
"""
from __future__ import annotations
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ..params import FaceParams

SKIN = (196, 150, 118)
SKIN_SH = (170, 124, 96)
HAIR = (58, 44, 36)
STUBBLE = (150, 112, 90)
SHIRT = (38, 62, 96)
SHIRT_SH = (28, 46, 74)
BG_TOP = np.array([70, 78, 88], np.float32)
BG_BOT = np.array([40, 44, 50], np.float32)
LIP = (150, 92, 82)
MOUTH_IN = (52, 22, 24)
TEETH = (232, 228, 218)
TONGUE = (176, 84, 88)
EYE_W = (238, 236, 230)
IRIS = (78, 96, 72)


class ProceduralRenderer:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width, self.height = width, height
        g = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
        bg = (BG_TOP * (1 - g) + BG_BOT * g).repeat(width, axis=1).astype(np.uint8)
        self._bg = Image.fromarray(bg, "RGB")
        self.s = height / 720.0
        self.FW, self.FH = int(420 * self.s), int(520 * self.s)
        try:
            self._font = ImageFont.load_default(size=int(26 * self.s))
        except TypeError:
            self._font = ImageFont.load_default()

    # geometry helpers --------------------------------------------------
    def _face_origin(self, p: FaceParams) -> tuple[float, float]:
        s = self.s
        cx = self.width / 2 + (p["head_yaw"] * 260 + p["head_tx"] * 900) * s
        cy = self.height * 0.47 + (p["head_pitch"] * 240 - p["head_ty"] * 900) * s
        return cx, cy

    def mouth_roi(self, p: FaceParams) -> tuple[int, int, int, int]:
        cx, cy = self._face_origin(p)
        s = self.s
        my = cy + 120 * s
        return (int(cx - 80 * s), int(my - 40 * s), int(cx + 80 * s), int(my + 70 * s))

    def render(self, p: FaceParams, badge: str | None = None) -> np.ndarray:
        s = self.s
        img = self._bg.copy()
        d = ImageDraw.Draw(img)
        W, H = self.width, self.height
        # shoulders / shirt with breathing rise
        by = H * 0.80 - p["breath"] * 6 * s
        d.ellipse([W / 2 - 360 * s, by, W / 2 + 360 * s, by + 520 * s], fill=SHIRT)
        d.polygon([(W / 2 - 70 * s, by + 10 * s), (W / 2, by + 90 * s), (W / 2 + 70 * s, by + 10 * s)], fill=SHIRT_SH)
        d.rectangle([W / 2 - 62 * s, by - 90 * s, W / 2 + 62 * s, by + 30 * s], fill=SKIN_SH)  # neck

        # face drawn on its own layer, then rolled and pasted
        layer = Image.new("RGBA", (self.FW, self.FH), (0, 0, 0, 0))
        f = ImageDraw.Draw(layer)
        self._draw_face(f, p)
        layer = layer.rotate(math.degrees(p["head_roll"]), resample=Image.BILINEAR)
        cx, cy = self._face_origin(p)
        img.paste(layer, (int(cx - self.FW / 2), int(cy - self.FH / 2)), layer)
        if badge:
            self._badge(d, badge)
        return np.asarray(img)

    def _draw_face(self, f: ImageDraw.ImageDraw, p: FaceParams) -> None:
        s = self.s
        FW, FH = self.FW, self.FH
        cx, cy = FW / 2, FH / 2
        yaw = p["head_yaw"]
        ex = yaw * 60 * s  # features shift with yaw (fake 3D)
        jaw = p["jaw_open"]
        # head
        f.ellipse([cx - 165 * s, cy - 215 * s, cx + 165 * s, cy + 205 * s + jaw * 18 * s], fill=SKIN)
        f.ellipse([cx - 150 * s + ex * 0.3, cy + 40 * s, cx + 150 * s + ex * 0.3, cy + 215 * s + jaw * 18 * s], fill=STUBBLE)
        f.ellipse([cx - 140 * s + ex * 0.3, cy + 20 * s, cx + 140 * s + ex * 0.3, cy + 185 * s + jaw * 12 * s], fill=SKIN)
        f.chord([cx - 170 * s, cy - 230 * s, cx + 170 * s, cy - 20 * s], 180, 360, fill=HAIR)
        f.ellipse([cx - 182 * s, cy - 40 * s, cx - 150 * s, cy + 45 * s], fill=SKIN_SH)  # ears
        f.ellipse([cx + 150 * s, cy - 40 * s, cx + 182 * s, cy + 45 * s], fill=SKIN_SH)
        # eyes
        for side, blink in ((-1, p["blink_l"]), (1, p["blink_r"])):
            ox = cx + side * 68 * s + ex
            oy = cy - 25 * s
            hw, hh = 34 * s, 17 * s * (1 - 0.35 * p["eye_squint"])
            f.ellipse([ox - hw, oy - hh, ox + hw, oy + hh], fill=EYE_W)
            gx = ox + p["gaze_x"] * 70 * s
            gy = oy - p["gaze_y"] * 50 * s
            f.ellipse([gx - 13 * s, gy - 13 * s, gx + 13 * s, gy + 13 * s], fill=IRIS)
            f.ellipse([gx - 6 * s, gy - 6 * s, gx + 6 * s, gy + 6 * s], fill=(20, 20, 20))
            lid = blink * (2 * hh + 2)
            f.rectangle([ox - hw - 2, oy - hh - 4 * s, ox + hw + 2, oy - hh + lid], fill=SKIN_SH)
            # brow
            inner = p["brow_inner_up"] * 26 * s - p["brow_furrow"] * 12 * s
            outer = p["brow_outer_up"] * 26 * s
            bx_in = ox - side * 30 * s
            bx_out = ox + side * 38 * s
            by0 = oy - 42 * s
            f.line([(bx_in + side * p["brow_furrow"] * 10 * s, by0 - inner), (bx_out, by0 - outer - 4 * s)], fill=HAIR, width=int(11 * s))
        # nose
        f.polygon([(cx + ex * 1.2, cy - 5 * s), (cx - 22 * s + ex * 1.2, cy + 65 * s), (cx + 22 * s + ex * 1.2, cy + 65 * s)], fill=SKIN_SH)
        self._draw_mouth(f, p, cx + ex, cy + 120 * s)

    def _draw_mouth(self, f, p: FaceParams, mx: float, my: float) -> None:
        s = self.s
        jaw, close, rnd, spread = p["jaw_open"], p["lip_close"], p["lip_round"], p["lip_spread"]
        smile = p["smile"]
        half_w = (58 + 26 * spread - 26 * rnd + 10 * smile) * s
        open_h = max(0.0, jaw * 62 * s * (1 - close) - close * 4 * s)
        open_h *= 1 - 0.25 * rnd
        corner_lift = smile * 16 * s
        up = my - open_h * 0.35 - p["upper_lip_raise"] * 6 * s
        lo = my + open_h * 0.65 - p["lower_lip_tuck"] * 10 * s
        lo = max(lo, up + 2 * s)
        lip_t = (9 + 4 * rnd) * s
        if open_h > 2 * s:
            pts = [(mx - half_w, my - corner_lift), (mx - half_w * 0.5, up), (mx + half_w * 0.5, up),
                   (mx + half_w, my - corner_lift), (mx + half_w * 0.5, lo), (mx - half_w * 0.5, lo)]
            f.polygon(pts, fill=MOUTH_IN)
            t = p["teeth_show"]
            if t > 0.05:
                th = min(open_h * 0.45, 14 * s) * t
                f.rectangle([mx - half_w * 0.55, up, mx + half_w * 0.55, up + th], fill=TEETH)
            if p["tongue_show"] > 0.1:
                tw = half_w * 0.45
                f.ellipse([mx - tw, up + open_h * 0.25, mx + tw, up + open_h * 0.25 + 18 * s * p["tongue_show"]], fill=TONGUE)
        # lips
        f.line([(mx - half_w, my - corner_lift), (mx - half_w * 0.5, up), (mx + half_w * 0.5, up), (mx + half_w, my - corner_lift)], fill=LIP, width=int(lip_t))
        f.line([(mx - half_w, my - corner_lift), (mx - half_w * 0.5, lo), (mx + half_w * 0.5, lo), (mx + half_w, my - corner_lift)], fill=LIP, width=int(lip_t * 1.15))
        if p["lower_lip_tuck"] > 0.3:
            f.rectangle([mx - half_w * 0.45, lo - 6 * s, mx + half_w * 0.45, lo - 6 * s + 6 * s * p["teeth_show"]], fill=TEETH)

    def _badge(self, d: ImageDraw.ImageDraw, text: str) -> None:
        s = self.s
        x0, y0 = 24 * s, self.height - 70 * s
        d.rounded_rectangle([x0, y0, x0 + (22 + 14 * len(text)) * s, y0 + 46 * s], radius=int(10 * s), fill=(20, 20, 24))
        d.text((x0 + 14 * s, y0 + 9 * s), text, fill=(240, 200, 120), font=self._font)

    def close(self) -> None:
        self._bg = None
