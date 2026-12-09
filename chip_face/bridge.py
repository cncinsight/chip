"""Glue between the session service's existing messages and the engine.

The session service keeps owning the "chip" data channel and the voice state.
It calls these hooks; nothing in the app, protocol, grant flow or endpoint
changes. Message shapes below are the service's internal events, not new
wire messages.
"""
from __future__ import annotations
from .engine import FaceEngine


class FaceBridge:
    def __init__(self, engine: FaceEngine, clock):
        self.e = engine
        self.now = clock  # callable -> session seconds (FaceMediaSource.now)

    # outbound "state" message the service already sends to the app
    def on_state(self, state: str, reason: str = "") -> None:
        self.e.set_state(state, reason, t=self.now())

    # Piper synthesis for an outbound "answer": stream chunks as they are produced
    def on_tts_begin(self, utterance_id: str, sample_rate: int, tone_markers=None) -> None:
        self.e.begin_utterance(utterance_id, sample_rate, tone_markers, t=self.now())

    def on_tts_chunk(self, utterance_id: str, pcm, alignments=None) -> None:
        self.e.push_audio(utterance_id, pcm, t=self.now(), alignments=alignments)

    def on_tts_end(self, utterance_id: str) -> None:
        self.e.end_utterance(utterance_id, t=self.now())

    # inbound "stop" (barge-in) from the app
    def on_stop(self) -> None:
        self.e.stop(t=self.now())

    # Faster-Whisper segment boundary while the user talks ("transcript" partials)
    def on_user_segment(self) -> None:
        self.e.user_phrase_boundary(t=self.now())

    def diagnostics(self) -> dict:
        return self.e.diag.snapshot()

    def speaking_audio_active(self) -> bool:
        """True while the engine is actually playing speech, for the service to
        base its Speaking/Ready transitions on real playout rather than a timer."""
        return self.e.busy_speaking(self.now())
