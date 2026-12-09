"""FaceEngine: speech audio + session state in, FaceParams + frames + audio out.

Clock: everything runs on one session clock `t` (seconds since session start).
The video track asks for frame(t) every 40 ms; the audio track pulls PCM for
the same clock. Because the engine both plays the audio and draws the mouth,
it can look ahead in the speech (coarticulation needs ~120-200 ms of future)
without breaking sync: an utterance starts playing `lookahead_s` after its
first audio arrives (Piper renders whole sentences faster than real time, so
in practice the future is already buffered).
"""
from __future__ import annotations
import dataclasses
import math
import time
import uuid
import numpy as np
from scipy.signal import resample_poly

from .params import FaceParams, IDX, N_PARAMS, MOUTH, LIMITS
from .audio_features import FeatureStream, HOP, SR as FEAT_SR
from .visemes import VisemeClassifier, Coarticulator, TARGETS, V
from .behavior import (VoiceState, Tone, tone_from_markers, STATE_EXPR, IDLE_GAIN, GAZE_POLICY,
                       DEFAULT_GAZE, AFFECT, Spring, Nodder)
from .idle import Blinker, Gaze, Breath, HeadDrift, MicroExpression
from .diagnostics import SessionDiagnostics

OUT_SR = 48000
SIL = TARGETS[V["sil"]]


@dataclasses.dataclass
class EngineConfig:
    fps: int = 25
    lookahead_s: float = 0.12        # buffered future speech before playout starts
    sync_lead_s: float = 0.02        # compensates the articulator spring's group delay
    settle_s: float = 0.30           # normal expression transition (speech end -> idle)
    bargein_settle_s: float = 0.10   # expression transition inside a barge-in window
    mouth_settle_s: float = 0.09     # articulator inertia
    mouth_stop_settle_s: float = 0.06
    seed: int | None = None
    render_budget_ms: float = 32.0   # degrade if sustained above this (40 ms frame)
    degrade_after_frames: int = 25
    viseme_model: str | None = None  # path to a LearnedVisemeModel .npz; None = knowledge-based


class Utterance:
    def __init__(self, uid: str, sr: int, tone: Tone, t_arrival: float, classifier=None):
        self.uid, self.sr, self.tone = uid, sr, tone
        self.fs = FeatureStream(sr)
        self.pcm48 = np.zeros(0, np.float32)
        self._rest = np.zeros(0, np.float32)
        self.env = np.zeros(0, np.float32)     # 10 ms RMS envelope at feature rate
        self.P = np.zeros((0, len(TARGETS)), np.float32)
        self.closed = False
        self.t_arrival = t_arrival
        self.start_t: float | None = None
        self.cut_t: float | None = None
        self._clf = classifier or VisemeClassifier()
        self.alignments: list | None = []      # (phoneme, n_samples); None once any chunk lacks them
        self.source = "audio"

    def push(self, pcm: np.ndarray, alignments=None) -> None:
        if alignments is None:
            self.alignments = None
        elif self.alignments is not None:
            self.alignments.extend((a[0], int(a[1])) for a in alignments)
        x = np.asarray(pcm)
        x = x.astype(np.float32) / 32768.0 if x.dtype.kind == "i" else x.astype(np.float32)
        if self.fs.push(x):
            self._refresh()
        x = np.concatenate([self._rest, x])
        g = math.gcd(self.sr, OUT_SR)
        block = self.sr // g
        n = (len(x) // block) * block
        self._rest = x[n:]
        if n:
            self.pcm48 = np.concatenate([self.pcm48, resample_poly(x[:n], OUT_SR // g, self.sr // g).astype(np.float32)])

    def close(self) -> None:
        if self._rest.size:
            g = math.gcd(self.sr, OUT_SR)
            self.pcm48 = np.concatenate([self.pcm48, resample_poly(self._rest, OUT_SR // g, self.sr // g).astype(np.float32)])
            self._rest = np.zeros(0, np.float32)
        self.fs.close()
        self.closed = True
        self._refresh()

    def _refresh(self) -> None:
        X = self.fs.matrix()
        if self.alignments:
            from .phonemes import alignment_posteriors
            self.P = alignment_posteriors(self.alignments, self.sr)
            self.source = "tts_alignment"
        else:
            self.P = self._clf.posteriors(X)
            self.source = "audio"
        self.env = np.power(10, X[:, 0] / 20).astype(np.float32)  # relative amplitude

    @property
    def duration(self) -> float:
        return len(self.pcm48) / OUT_SR

    def end_t(self) -> float:
        if self.start_t is None:
            return math.inf
        end = self.start_t + self.duration if self.closed else math.inf
        return min(end, self.cut_t) if self.cut_t is not None else end


class FaceEngine:
    def __init__(self, renderer=None, config: EngineConfig | None = None, session_id: str | None = None,
                 still_renderer=None, on_health=None):
        self.cfg = config or EngineConfig()
        self.session_id = session_id or uuid.uuid4().hex[:12]
        seed = self.cfg.seed if self.cfg.seed is not None else int.from_bytes(uuid.uuid4().bytes[:4], "little")
        self.rng = np.random.default_rng(seed)
        self.renderer = renderer
        self.still_renderer = still_renderer
        self.on_health = on_health
        self.diag = SessionDiagnostics(self.session_id, self.cfg.fps)
        self.coart = Coarticulator(hop_s=HOP / FEAT_SR)
        self.classifier = None
        if self.cfg.viseme_model:
            from .learned import LearnedVisemeModel
            self.classifier = LearnedVisemeModel.load(self.cfg.viseme_model)
        # behaviour state
        self.state = VoiceState.OFF
        self.state_reason = ""
        self.state_t = 0.0
        self.tone = Tone.NEUTRAL
        self.affect_level = 0.0
        self.queue: list[Utterance] = []
        self.by_id: dict[str, Utterance] = {}
        self.bargein_until = -1.0
        self.think_side = 1.0
        # dynamics
        self.expr = Spring(N_PARAMS, self.cfg.settle_s)
        self.mouth = Spring(8, self.cfg.mouth_settle_s)
        self.mouth.snap(SIL)
        self.blink = Blinker(self.rng)
        self.gaze = Gaze(self.rng)
        self.gaze.on_saccade = lambda t: self.blink.request(t) if self.rng.random() < 0.35 else None
        self.breath = Breath(self.rng)
        self.head = HeadDrift(self.rng)
        self.micro = MicroExpression(self.rng)
        self.nod = Nodder(self.rng)
        self.accent = 0.0
        self._env_slow = 0.0
        self._last_accent_t = -10.0
        self.t = 0.0
        self._degraded = False
        self._slow_frames = 0
        self._retry_t = math.inf
        self.closed = False
        self.last_params = FaceParams()

    # ------------------------------------------------------------------ inputs
    def set_state(self, state, reason: str = "", t: float | None = None) -> None:
        t = self.t if t is None else t
        st = state if isinstance(state, VoiceState) else VoiceState.parse(state)
        if st == self.state and reason == self.state_reason:
            return
        prev, self.state, self.state_reason, self.state_t = self.state, st, reason, t
        fast = t < self.bargein_until
        self.expr.set_settle(self.cfg.bargein_settle_s if fast else self.cfg.settle_s)
        if st == VoiceState.LISTENING:
            self.gaze.retarget(t, self.rng.normal(0, 0.01, 2))          # immediate eye contact
            self.gaze.next_t = t + 1.5
        elif st == VoiceState.THINKING:
            self.think_side = 1.0 if self.rng.random() < 0.5 else -1.0
            self.gaze.next_t = t + float(self.rng.uniform(0.15, 0.3))  # aversion shortly after
        elif st == VoiceState.SPEAKING and self.rng.random() < 0.5:
            self.gaze.next_t = t + 0.05                                 # look-away at turn start (Kendon)
        if prev == VoiceState.SPEAKING and st != VoiceState.SPEAKING:
            self.blink.request(t + 0.15)

    def set_tone(self, tone_or_markers) -> None:
        self.tone = tone_or_markers if isinstance(tone_or_markers, Tone) else tone_from_markers(tone_or_markers)

    def begin_utterance(self, uid: str | None = None, sr: int = 22050, markers=None, t: float | None = None) -> str:
        t = self.t if t is None else t
        uid = uid or uuid.uuid4().hex[:8]
        u = Utterance(uid, sr, tone_from_markers(markers) if markers is not None else Tone.NEUTRAL, t, self.classifier)
        self.queue.append(u)
        self.by_id[uid] = u
        return uid

    def push_audio(self, uid: str, pcm: np.ndarray, t: float | None = None, alignments=None) -> None:
        """alignments: optional Piper AudioChunk.phoneme_alignments as (phoneme, num_samples)."""
        u = self.by_id.get(uid)
        if u is None or u.cut_t is not None:
            return  # stopped utterances never resume
        u.push(pcm, alignments)
        self._schedule(self.t if t is None else t)

    def end_utterance(self, uid: str, t: float | None = None) -> None:
        u = self.by_id.get(uid)
        if u is not None and not u.closed:
            u.close()
            self._schedule(self.t if t is None else t)

    def speak(self, pcm: np.ndarray, sr: int, markers=None, t: float | None = None, alignments=None) -> str:
        uid = self.begin_utterance(sr=sr, markers=markers, t=t)
        self.push_audio(uid, pcm, t, alignments)
        self.end_utterance(uid, t)
        return uid

    def stop(self, t: float | None = None) -> None:
        """Barge-in: cut audio now, mouth closes fast, next state change is fast."""
        t = self.t if t is None else t
        for u in self.queue:
            if u.start_t is None or u.start_t > t:
                u.cut_t = -1.0
            elif u.end_t() > t:
                u.cut_t = t
        for u in self.queue:
            if u.cut_t is not None and u.cut_t < 0:
                self.by_id.pop(u.uid, None)
        self.queue = [u for u in self.queue if not (u.cut_t is not None and u.cut_t < 0)]
        self.bargein_until = t + 0.4
        self.mouth.set_settle(self.cfg.mouth_stop_settle_s)
        self.expr.set_settle(self.cfg.bargein_settle_s)

    def user_phrase_boundary(self, t: float | None = None) -> None:
        t = self.t if t is None else t
        if self.state == VoiceState.LISTENING:
            self.nod.trigger(t)

    def _schedule(self, t: float) -> None:
        prev_end = t
        for u in self.queue:
            if u.cut_t is not None and u.cut_t < 0:
                continue
            if u.start_t is None:
                buffered = u.duration
                if buffered >= self.cfg.lookahead_s or u.closed:
                    u.start_t = max(prev_end, u.t_arrival + min(self.cfg.lookahead_s, buffered if u.closed else self.cfg.lookahead_s))
                else:
                    break
            prev_end = u.end_t()
            if math.isinf(prev_end):
                break

    # ------------------------------------------------------------------ speech
    def _active(self, t: float) -> Utterance | None:
        for u in self.queue:
            if u.start_t is not None and u.start_t <= t < u.end_t():
                return u
        return None

    def _mouth_target(self, t: float) -> tuple[np.ndarray, float, Utterance | None]:
        tl = t + self.cfg.sync_lead_s
        u = self._active(tl)
        if u is None:
            return SIL, 0.0, None
        idx = (tl - u.start_t) * FEAT_SR / HOP
        P = u.P
        need = int(idx) + self.coart.n + 1
        if not u.closed and len(P) < need:
            self.diag.lookahead_starved_frames += 1
            if len(P) == 0:
                return SIL, 0.0, u
            P = np.concatenate([P, np.repeat(P[-1:], need - len(P), axis=0)])
        tgt = self.coart.articulate(P, idx)
        k = min(int(idx), len(u.env) - 1)
        env = float(u.env[k]) if k >= 0 else 0.0
        return tgt, env, u

    # ------------------------------------------------------------------ frames
    def frame(self, t: float) -> FaceParams:
        """Advance the face to session time t and return its parameters."""
        dt = max(1e-3, min(0.2, t - self.t)) if self.t else 1.0 / self.cfg.fps
        self.t = t
        st = self.state
        g = IDLE_GAIN[st]
        if t >= self.bargein_until:
            self.mouth.set_settle(self.cfg.mouth_settle_s)
            if self.bargein_until > 0:
                self.expr.set_settle(self.cfg.settle_s)
                self.bargein_until = -1.0

        # speech layer
        mtgt, env, u = self._mouth_target(t)
        if u is not None and st != VoiceState.SPEAKING:
            self.diag.audio_without_speaking += 1
        mouth = self.mouth.step(mtgt, dt)
        speaking_now = u is not None
        if u is not None and u.tone != Tone.NEUTRAL:
            self.tone = u.tone
        # accents (beat gestures): energy rises well above its slow average
        self._env_slow += (env - self._env_slow) * min(1.0, dt / 0.4)
        if speaking_now and env > 0.55 and env > 1.6 * self._env_slow and t - self._last_accent_t > 0.35:
            self._last_accent_t = t
        self.accent = math.exp(-((t - self._last_accent_t) / 0.18) ** 2) if speaking_now or t - self._last_accent_t < 0.5 else 0.0

        # affect: rises while the service-signalled tone is active, fades 1.5 s after speech
        want = 1.0 if self.tone != Tone.NEUTRAL and (speaking_now or st == VoiceState.SPEAKING) else 0.0
        self.affect_level += (want - self.affect_level) * min(1.0, dt / (0.4 if want else 1.5))
        if self.affect_level < 0.01 and want == 0:
            self.tone = Tone.NEUTRAL

        # expression layer
        target = STATE_EXPR[st].copy()
        if st == VoiceState.THINKING:
            target[IDX["brow_furrow"]] *= 0.4 + 0.6 * math.exp(-(t - self.state_t) / 1.2)
        target += AFFECT[self.tone] * self.affect_level
        sm, br = self.micro.step(dt)
        target[IDX["smile"]] += sm * g
        target[IDX["brow_inner_up"]] += max(0.0, br) * g
        target[IDX["brow_outer_up"]] += 0.10 * self.accent
        expr = self.expr.step(target, dt)

        out = expr.copy()
        out[MOUTH] = mouth
        out[IDX["lip_close"]] += expr[IDX["lip_close"]] * (0.0 if speaking_now else 1.0)
        # eyes
        policy = dict(GAZE_POLICY.get(st, DEFAULT_GAZE))
        if st == VoiceState.THINKING:
            policy["avert"] = (policy["avert"][0] * self.think_side, policy["avert"][1])
        if g > 0:
            gz = self.gaze.step(t, dt, policy)
            bl, br_ = self.blink.step(t)
        else:
            gz, bl, br_ = np.zeros(2), 0.0, 0.0
        out[IDX["gaze_x"]], out[IDX["gaze_y"]] = gz
        out[IDX["blink_l"]] = max(bl, out[IDX["eye_squint"]] * 0.3)
        out[IDX["blink_r"]] = max(br_, out[IDX["eye_squint"]] * 0.3)
        # head
        h = self.head.step(t, dt) * g
        out[IDX["head_pitch"]] += h[0] + self.nod.step(t) + 0.02 * self.accent + 0.02 * mouth[0]
        out[IDX["head_yaw"]] += h[1]
        out[IDX["head_roll"]] += h[2]
        out[IDX["head_tx"]] += h[3]
        b = self.breath.step(dt, speaking_now) * g
        out[IDX["breath"]] = b
        out[IDX["head_ty"]] += h[4] + 0.004 * b
        self.last_params = FaceParams(out).clipped()
        return self.last_params

    def render(self, t: float):
        """frame(t) + draw + verify. Returns (rgb uint8 HxWx3, FaceParams)."""
        p = self.frame(t)
        still = self._degraded or self.state in (VoiceState.OFF, VoiceState.UNAVAILABLE)
        r = self.still_renderer if still and self.still_renderer is not None else self.renderer
        badge = self._badge()
        t0 = time.perf_counter()
        try:
            rgb = r.render(p, badge=badge)
        except Exception as e:  # model fault -> honest fallback, never black
            self._degrade(t, f"render_fault:{type(e).__name__}")
            r = self.still_renderer
            rgb = r.render(p, badge=self._badge())
        ms = (time.perf_counter() - t0) * 1000
        if r is self.renderer:
            self._watch(t, ms)
        elif self._degraded and t >= self._retry_t:
            self._try_recover(t, p)
        audio_env = self.audio_envelope(t)
        mouth_px = None
        roi = getattr(r, "mouth_roi", None)
        if roi is not None and not still:
            from .diagnostics import mouth_openness_px
            mouth_px = mouth_openness_px(rgb, roi(p))
        self.diag.observe_frame(t, rgb, ms, self.state.value, audio_env, mouth_px)
        return rgb, p

    def _badge(self) -> str | None:
        if self._degraded:
            return f"Paused — {self.diag.health_reason}"
        if self.state == VoiceState.UNAVAILABLE:
            return f"Unavailable — {self.state_reason or 'no reason given'}"
        if self.state == VoiceState.PAUSED:
            return "Paused" + (f" — {self.state_reason}" if self.state_reason else "")
        return None

    def _watch(self, t: float, ms: float) -> None:
        self._slow_frames = self._slow_frames + 1 if ms > self.cfg.render_budget_ms else 0
        if self._slow_frames >= self.cfg.degrade_after_frames:
            self._degrade(t, f"gpu_pressure:render_{ms:.0f}ms")

    def _degrade(self, t: float, reason: str) -> None:
        if not self._degraded:
            self._degraded = True
            self._retry_t = t + 10.0
            self.diag.set_health(t, "degraded", reason)
            if self.on_health:
                self.on_health({"health": "degraded", "show_state": "Paused", "reason": reason})

    def _try_recover(self, t: float, p: FaceParams) -> None:
        t0 = time.perf_counter()
        try:
            self.renderer.render(p, badge=None)
            ok = (time.perf_counter() - t0) * 1000 < self.cfg.render_budget_ms
        except Exception:
            ok = False
        if ok:
            self._degraded, self._slow_frames = False, 0
            self.diag.set_health(t, "ok", "")
            if self.on_health:
                self.on_health({"health": "ok", "reason": ""})
        else:
            self._retry_t = t + 10.0

    # ------------------------------------------------------------------ audio out
    def pull_audio(self, t0: float, n: int) -> np.ndarray:
        """48 kHz mono float32 PCM for [t0, t0 + n/48000). Silence where nothing plays."""
        out = np.zeros(n, np.float32)
        t1 = t0 + n / OUT_SR
        for u in self.queue:
            if u.start_t is None or u.start_t >= t1 or u.end_t() <= t0:
                continue
            a = int(round((max(t0, u.start_t) - u.start_t) * OUT_SR))
            b = int(round((min(t1, u.end_t()) - u.start_t) * OUT_SR))
            o = int(round((max(t0, u.start_t) - t0) * OUT_SR))
            seg = u.pcm48[a:b]
            if len(seg) < b - a and not u.closed:
                self.diag.audio_underrun_ms += (b - a - len(seg)) / OUT_SR * 1000
            out[o:o + len(seg)] = seg[: n - o]
        self._gc(t0)
        return out

    def audio_envelope(self, t: float) -> float:
        u = self._active(t)
        if u is None:
            return 0.0
        a = int((t - u.start_t) * OUT_SR)
        seg = u.pcm48[max(0, a - 480): a + 480]
        return float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0

    def _gc(self, t: float) -> None:
        keep = []
        for u in self.queue:
            if u.end_t() < t - 1.0:
                self.by_id.pop(u.uid, None)
            else:
                keep.append(u)
        self.queue = keep

    def busy_speaking(self, t: float) -> bool:
        return self._active(t) is not None

    # ------------------------------------------------------------------ teardown
    def close(self) -> dict:
        """Release everything this session holds. Returns final diagnostics."""
        snap = self.diag.snapshot()
        self.queue.clear()
        self.by_id.clear()
        if self.renderer is not None and hasattr(self.renderer, "close"):
            self.renderer.close()
        self.closed = True
        return snap
