"""The Facial Action vector: the single contract between gesture brain and renderer.

All values are unitless. Articulators are in [0, 1] unless noted; pose and gaze
are signed and small (radians / normalized units). Keeping this vector the only
thing a renderer sees is what makes the renderer replaceable.
"""
from __future__ import annotations
import numpy as np

PARAM_NAMES = (
    # mouth / articulators (driven by speech layer)
    "jaw_open",        # 0 closed .. 1 wide (aa)
    "lip_close",       # bilabial seal (p/b/m)
    "lip_round",       # protrusion/rounding (oo, w, sh)
    "lip_spread",      # corners back (ee, s)
    "upper_lip_raise", # f/v lower lip tuck shows upper teeth
    "lower_lip_tuck",  # lower lip under upper teeth (f/v)
    "teeth_show",
    "tongue_show",     # th, l
    # expression (behavior + affect layers)
    "smile",
    "brow_inner_up",
    "brow_outer_up",
    "brow_furrow",
    "eye_squint",
    "blink_l",
    "blink_r",
    # gaze, radians-ish, +x = viewer's right, +y = up
    "gaze_x",
    "gaze_y",
    # head pose, radians / normalized translation
    "head_pitch",
    "head_yaw",
    "head_roll",
    "head_tx",
    "head_ty",
    "breath",          # chest/shoulder rise 0..1
)
IDX = {n: i for i, n in enumerate(PARAM_NAMES)}
N_PARAMS = len(PARAM_NAMES)
MOUTH = [IDX[n] for n in PARAM_NAMES[:8]]

# hard limits keep every layer sum physically plausible (no "actor" faces)
LIMITS = np.array([
    (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1),
    (-0.2, 0.6), (0, 0.6), (0, 0.6), (0, 0.6), (0, 0.5), (0, 1), (0, 1),
    (-0.35, 0.35), (-0.25, 0.25),
    (-0.2, 0.2), (-0.3, 0.3), (-0.12, 0.12), (-0.05, 0.05), (-0.05, 0.05),
    (0, 1),
], dtype=np.float32)


class FaceParams:
    __slots__ = ("v",)

    def __init__(self, v: np.ndarray | None = None):
        self.v = np.zeros(N_PARAMS, np.float32) if v is None else v.astype(np.float32, copy=True)

    def __getitem__(self, name: str) -> float:
        return float(self.v[IDX[name]])

    def __setitem__(self, name: str, val: float) -> None:
        self.v[IDX[name]] = val

    def clipped(self) -> "FaceParams":
        return FaceParams(np.clip(self.v, LIMITS[:, 0], LIMITS[:, 1]))

    def as_dict(self) -> dict:
        return {n: round(float(x), 4) for n, x in zip(PARAM_NAMES, self.v)}
