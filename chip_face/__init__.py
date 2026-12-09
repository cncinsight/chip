"""chip_face — audio-driven facial gesture engine for CHIP (WO-139).

Layer A (this package, CPU, deterministic): speech audio + session state ->
a per-frame Facial Action vector (FaceParams).
Layer B (pluggable renderer): FaceParams -> RGB frame. A procedural renderer
ships for tests/fallback; the LivePortrait-motion-space adapter is the
photoreal path on the L40S.
"""
from .params import FaceParams, PARAM_NAMES
from .engine import FaceEngine, EngineConfig
from .behavior import VoiceState, Tone

__all__ = ["FaceParams", "PARAM_NAMES", "FaceEngine", "EngineConfig", "VoiceState", "Tone"]
