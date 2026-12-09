"""WebRTC media for the face engine (aiortc).

One FaceMediaSource per voice session renders on a single 25 fps clock. Any
number of viewer tracks read from it, so a late joiner gets the *current*
frame at once, and its sender (new encoder) starts with a keyframe. aiortc
already turns PLI/FIR into a forced keyframe (RTCRtpSender._send_keyframe);
instrument_sender() counts those requests into the session diagnostics.

Audio and video share the session clock: video pts = frame_index * 3600
(90 kHz), audio pts = sample_index (48 kHz), both from t = 0 at session start.
"""
from __future__ import annotations
import asyncio
import fractions
import time
import numpy as np

try:
    import av
    from aiortc import MediaStreamTrack
except ImportError as e:  # pragma: no cover
    raise ImportError("chip_face.rtc needs aiortc + av: pip install aiortc") from e

from .engine import FaceEngine, OUT_SR

VIDEO_TB = fractions.Fraction(1, 90000)
AUDIO_TB = fractions.Fraction(1, OUT_SR)
AUDIO_PTIME = 0.02


class FaceMediaSource:
    def __init__(self, engine: FaceEngine, loop_executor=None):
        self.engine = engine
        self.fps = engine.cfg.fps
        self.t0 = time.monotonic()
        self.frame_index = -1
        self.latest: tuple[int, np.ndarray] | None = None
        self._cond = asyncio.Condition()
        self._task: asyncio.Task | None = None
        self._executor = loop_executor
        self.first_frame_s: float | None = None

    def now(self) -> float:
        return time.monotonic() - self.t0

    async def start(self) -> None:
        if self._task is None:
            await self._render_one()          # a real picture exists before any viewer asks
            self._task = asyncio.create_task(self._run())

    async def _render_one(self) -> None:
        k = max(self.frame_index + 1, int(self.now() * self.fps))
        t = k / self.fps
        loop = asyncio.get_running_loop()
        rgb, _ = await loop.run_in_executor(self._executor, self.engine.render, t)
        self.frame_index = k
        if self.first_frame_s is None:
            self.first_frame_s = self.now()
        async with self._cond:
            self.latest = (k, rgb)
            self._cond.notify_all()

    async def _run(self) -> None:
        try:
            while True:
                nxt = (self.frame_index + 1) / self.fps
                await asyncio.sleep(max(0.0, nxt - self.now()))
                await self._render_one()
        except asyncio.CancelledError:
            pass

    async def next_frame(self, after: int) -> tuple[int, np.ndarray]:
        async with self._cond:
            await self._cond.wait_for(lambda: self.latest is not None and self.latest[0] > after)
            return self.latest

    def current_frame(self) -> tuple[int, np.ndarray] | None:
        return self.latest

    async def stop(self) -> dict:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        return self.engine.close()


class FaceVideoTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, source: FaceMediaSource):
        super().__init__()
        self.source = source
        self._last = -1

    async def recv(self):
        if self._last < 0 and self.source.current_frame() is not None:
            k, rgb = self.source.current_frame()   # late joiner: current picture, no wait
        else:
            k, rgb = await self.source.next_frame(self._last)
        self._last = k
        f = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        f.pts = k * (90000 // self.source.fps)
        f.time_base = VIDEO_TB
        return f


class FaceAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, source: FaceMediaSource):
        super().__init__()
        self.source = source
        self._next_s: int | None = None

    async def recv(self):
        n = int(OUT_SR * AUDIO_PTIME)
        if self._next_s is None:
            self._next_s = int(self.source.now() * OUT_SR) // n * n
        t = self._next_s / OUT_SR
        await asyncio.sleep(max(0.0, t - self.source.now()))
        pcm = self.source.engine.pull_audio(t, n)
        s16 = (np.clip(pcm, -1, 1) * 32767).astype(np.int16).reshape(1, -1)
        f = av.AudioFrame.from_ndarray(s16, format="s16", layout="mono")
        f.sample_rate = OUT_SR
        f.pts = self._next_s
        f.time_base = AUDIO_TB
        self._next_s += n
        return f


def instrument_sender(sender, diag) -> None:
    """Count PLI/FIR keyframe requests from this viewer into diagnostics."""
    orig = sender._send_keyframe

    def counted():
        diag.keyframes_requested += 1
        orig()

    sender._send_keyframe = counted
