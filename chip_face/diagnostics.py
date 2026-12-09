"""Per-session proof: content-verified frames, sync estimate, state, health.

"Frames flowed" never counts as "face worked": every sampled frame is checked
for picture content (mean luma + non-dark pixel ratio), and the lip-sync
estimate is computed from the rendered pixels of the mouth region, not from
the parameters that were requested.
"""
from __future__ import annotations
import collections
import os
import time
import numpy as np

LIVE_STATES = {"Ready", "Listening", "Thinking", "Speaking"}


def luma_stats(rgb: np.ndarray, step: int = 8) -> tuple[float, float]:
    s = rgb[::step, ::step].astype(np.float32)
    y = 0.299 * s[..., 0] + 0.587 * s[..., 1] + 0.114 * s[..., 2]
    return float(y.mean()), float((y > 24).mean())


def is_black(mean_luma: float, nondark: float) -> bool:
    return mean_luma < 20 or nondark < 0.05


def mouth_openness_px(rgb: np.ndarray, roi: tuple[int, int, int, int]) -> float:
    """Fraction of dark (mouth-interior) pixels inside the mouth ROI, relative to
    the ROI's own median brightness (works for any skin tone / lighting)."""
    x0, y0, x1, y1 = roi
    r = rgb[y0:y1:2, x0:x1:2].astype(np.float32)
    if r.size == 0:
        return 0.0
    y = 0.299 * r[..., 0] + 0.587 * r[..., 1] + 0.114 * r[..., 2]
    return float((y < 0.45 * np.median(y)).mean())


def rss_mb() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
    except OSError:
        return float("nan")


class SessionDiagnostics:
    def __init__(self, session_id: str, fps: int, sample_every: int = 5):
        self.session_id = session_id
        self.fps = fps
        self.sample_every = sample_every
        self.t_created = time.time()
        self.frames_rendered = 0
        self.frames_sampled = 0
        self.frames_content_ok = 0
        self.black_frames = 0
        self.black_while_live = 0
        self.black_intervals: list[tuple[float, float, str]] = []
        self._black_open: tuple[float, str] | None = None
        self.last_luma = (0.0, 0.0)
        self.render_ms = collections.deque(maxlen=750)
        self.audio_underrun_ms = 0.0
        self.lookahead_starved_frames = 0
        self.audio_without_speaking = 0
        self.keyframes_requested = 0
        self.state = "Off"
        self.health = "ok"
        self.health_reason = ""
        self.health_events: list[tuple[float, str, str]] = []
        self._sync = collections.deque(maxlen=fps * 12)  # (audio_env, mouth_px)
        self.first_frame_wall = None

    # ---- observation -------------------------------------------------
    def observe_frame(self, t: float, rgb: np.ndarray, render_ms: float, state: str,
                      audio_env: float, mouth_px: float | None) -> None:
        self.frames_rendered += 1
        if self.first_frame_wall is None:
            self.first_frame_wall = time.time()
        self.render_ms.append(render_ms)
        self.state = state
        if mouth_px is not None:
            self._sync.append((audio_env, mouth_px))
        if self.frames_rendered % self.sample_every != 1 and self.sample_every > 1:
            return
        m, nd = luma_stats(rgb)
        self.last_luma = (m, nd)
        self.frames_sampled += 1
        if is_black(m, nd):
            self.black_frames += 1
            if state in LIVE_STATES:
                self.black_while_live += 1
            if self._black_open is None:
                self._black_open = (t, state)
        else:
            self.frames_content_ok += 1
            if self._black_open is not None:
                self.black_intervals.append((self._black_open[0], t, self._black_open[1]))
                self._black_open = None

    def set_health(self, t: float, health: str, reason: str = "") -> None:
        if (health, reason) != (self.health, self.health_reason):
            self.health, self.health_reason = health, reason
            self.health_events.append((round(t, 3), health, reason))

    # ---- estimates -----------------------------------------------------
    def lip_sync_offset_ms(self) -> float | None:
        """Lag (ms) of rendered mouth opening relative to audio envelope.
        Positive = video late. None if not enough speech in the window."""
        if len(self._sync) < self.fps * 3:
            return None
        a = np.array([s[0] for s in self._sync], np.float64)
        m = np.array([s[1] for s in self._sync], np.float64)
        if a.std() < 1e-4 or m.std() < 1e-4:
            return None
        a = (a - a.mean()) / a.std()
        m = (m - m.mean()) / m.std()
        maxlag = 5
        lags = np.arange(-maxlag, maxlag + 1)
        c = np.array([np.dot(a[max(0, -L):len(a) - max(0, L)], m[max(0, L):len(m) - max(0, -L)]) / (len(a) - abs(L)) for L in lags])
        k = int(np.argmax(c))
        frac = 0.0
        if 0 < k < len(c) - 1:
            den = c[k - 1] - 2 * c[k] + c[k + 1]
            frac = 0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0
        if c[k] < 0.2:
            return None
        return float((lags[k] + frac) * 1000.0 / self.fps)

    def snapshot(self) -> dict:
        r = np.array(self.render_ms) if self.render_ms else np.zeros(1)
        if self._black_open is not None:
            open_iv = [(self._black_open[0], None, self._black_open[1])]
        else:
            open_iv = []
        return {
            "session": self.session_id,
            "state": self.state,
            "health": self.health,
            "health_reason": self.health_reason,
            "frames_rendered": self.frames_rendered,
            "frames_sampled": self.frames_sampled,
            "frames_content_ok": self.frames_content_ok,
            "black_frames": self.black_frames,
            "black_while_live": self.black_while_live,
            "black_intervals": self.black_intervals + open_iv,
            "last_mean_luma": round(self.last_luma[0], 1),
            "last_nondark_ratio": round(self.last_luma[1], 3),
            "render_ms_p50": round(float(np.percentile(r, 50)), 2),
            "render_ms_p95": round(float(np.percentile(r, 95)), 2),
            "lip_sync_offset_ms": self.lip_sync_offset_ms(),
            "audio_underrun_ms": round(self.audio_underrun_ms, 1),
            "lookahead_starved_frames": self.lookahead_starved_frames,
            "audio_without_speaking_state": self.audio_without_speaking,
            "keyframes_requested": self.keyframes_requested,
            "rss_mb": round(rss_mb(), 1),
        }
