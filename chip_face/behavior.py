"""Voice-state behaviour, bounded affect and second-order articulator dynamics.

The engine never decides the voice state. It renders the state the session
service reports (VoiceState) and the tone the service signals (Tone).
"""
from __future__ import annotations
import enum
import math
import numpy as np
from .params import IDX, N_PARAMS


class VoiceState(str, enum.Enum):
    OFF = "Off"
    CONNECTING = "Connecting"
    READY = "Ready"
    LISTENING = "Listening"
    THINKING = "Thinking"
    SPEAKING = "Speaking"
    PAUSED = "Paused"
    UNAVAILABLE = "Unavailable"

    @classmethod
    def parse(cls, s: str) -> "VoiceState":
        for m in cls:
            if m.value.lower() == str(s).lower():
                return m
        raise ValueError(f"unknown voice state {s!r}")


class Tone(str, enum.Enum):
    NEUTRAL = "neutral"
    WARM = "warm"
    SERIOUS = "serious"


TONE_MARKERS = {
    "greeting": Tone.WARM, "good_news": Tone.WARM, "thanks": Tone.WARM, "warm": Tone.WARM,
    "alarm": Tone.SERIOUS, "fault": Tone.SERIOUS, "warning": Tone.SERIOUS, "serious": Tone.SERIOUS,
}


def tone_from_markers(markers) -> Tone:
    """Map the service's tone markers to a tone. Unknown or absent -> NEUTRAL.
    Serious wins over warm (an alarm delivered with a greeting is still an alarm)."""
    tones = {TONE_MARKERS.get(str(m).lower()) for m in (markers or [])}
    if Tone.SERIOUS in tones:
        return Tone.SERIOUS
    if Tone.WARM in tones:
        return Tone.WARM
    return Tone.NEUTRAL


def _vec(**kw) -> np.ndarray:
    v = np.zeros(N_PARAMS, np.float32)
    for k, x in kw.items():
        v[IDX[k]] = x
    return v


# expression offsets per state (small: "a machinist talking shop, not an actor")
STATE_EXPR = {
    VoiceState.OFF: _vec(),
    VoiceState.CONNECTING: _vec(),
    VoiceState.READY: _vec(smile=0.04),
    VoiceState.LISTENING: _vec(brow_inner_up=0.10, brow_outer_up=0.04, head_roll=0.025, head_pitch=-0.015, smile=0.03),
    VoiceState.THINKING: _vec(brow_furrow=0.12, lip_close=0.15, head_roll=-0.02, eye_squint=0.08),
    VoiceState.SPEAKING: _vec(brow_outer_up=0.03),
    VoiceState.PAUSED: _vec(),
    VoiceState.UNAVAILABLE: _vec(),
}

# how much of the idle layer is active (Off/Unavailable show a still portrait)
IDLE_GAIN = {
    VoiceState.OFF: 0.0, VoiceState.CONNECTING: 0.5, VoiceState.READY: 1.0,
    VoiceState.LISTENING: 0.7, VoiceState.THINKING: 0.9, VoiceState.SPEAKING: 1.0,
    VoiceState.PAUSED: 0.5, VoiceState.UNAVAILABLE: 0.0,
}

# gaze policy: probability of eye contact per fixation, mean fixation (s), aversion centre
GAZE_POLICY = {
    VoiceState.READY: dict(contact=0.65, fixation=1.8, avert=(0.0, -0.05), spread=0.12),
    VoiceState.LISTENING: dict(contact=0.9, fixation=2.2, avert=(0.0, -0.03), spread=0.05),
    VoiceState.THINKING: dict(contact=0.1, fixation=1.1, avert=(0.18, 0.12), spread=0.04),
    VoiceState.SPEAKING: dict(contact=0.75, fixation=1.5, avert=(0.1, -0.02), spread=0.08),
}
DEFAULT_GAZE = dict(contact=0.7, fixation=2.0, avert=(0.0, 0.0), spread=0.08)

AFFECT = {
    Tone.NEUTRAL: _vec(),
    Tone.WARM: _vec(smile=0.20, eye_squint=0.08, brow_inner_up=0.04),
    Tone.SERIOUS: _vec(brow_furrow=0.16, smile=-0.06, head_pitch=0.02),
}
AFFECT_GAIN_MAX = 1.0  # AFFECT already holds the bounded amplitude; never exceed it


class Spring:
    """Critically damped 2nd-order follower per parameter: x'' = w^2 (target - x) - 2 w x'.
    Settling to ~2% takes about 5.8 / w seconds."""

    def __init__(self, n: int, settle_s: float | np.ndarray):
        self.x = np.zeros(n, np.float32)
        self.v = np.zeros(n, np.float32)
        self.set_settle(settle_s)

    def set_settle(self, settle_s) -> None:
        self.w = (5.8 / np.maximum(np.asarray(settle_s, np.float32), 1e-3)).astype(np.float32) * np.ones_like(self.x)

    def step(self, target: np.ndarray, dt: float) -> np.ndarray:
        """Exact closed-form update (target held over dt): stable for any dt and stiffness.
        x(t) = target + (c1 + c2 t) e^{-wt},  c1 = x0 - target,  c2 = v0 + w c1."""
        w = self.w
        c1 = self.x - target
        c2 = self.v + w * c1
        e = np.exp(-w * dt)
        self.x = (target + (c1 + c2 * dt) * e).astype(np.float32)
        self.v = ((c2 - w * (c1 + c2 * dt)) * e).astype(np.float32)
        return self.x

    def snap(self, value: np.ndarray) -> None:
        self.x[:] = value
        self.v[:] = 0


class Nodder:
    """Back-channel nods while listening, triggered at the user's phrase boundaries."""

    def __init__(self, rng):
        self.rng = rng
        self.t0 = -10.0
        self.amp = 0.0

    def trigger(self, t: float) -> bool:
        if t - self.t0 < 2.0 or self.rng.random() > 0.65:
            return False
        self.t0 = t
        self.amp = float(self.rng.uniform(0.035, 0.06))
        return True

    def step(self, t: float) -> float:
        u = t - self.t0
        if u < 0 or u > 0.55:
            return 0.0
        return self.amp * math.sin(math.pi * u / 0.55) ** 2  # head pitch down then back
