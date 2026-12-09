import math
import time
import tracemalloc
import numpy as np
import pytest
from conftest import make_engine, run_frames
from chip_face.behavior import VoiceState, STATE_EXPR
from chip_face.params import IDX


def utter_end(e):
    u = e.queue[-1]
    return u.start_t + u.duration


def test_lips_move_with_speech_and_close_at_end(speech):
    pcm, sr, _ = speech
    e = make_engine()
    e.set_state("Ready", t=0)
    e.set_state("Speaking", t=1.0)
    e.speak(pcm, sr, t=1.0)
    end = utter_end(e)
    fr = run_frames(e, 0, end + 1.0)
    jaw = np.array([p["jaw_open"] for t, p in fr if 1.2 < t < end - 0.1])
    assert jaw.max() > 0.35 and jaw.std() > 0.08, "mouth must articulate, not hang"
    # opening/closing cycles roughly at syllable rate (2-7 Hz), i.e. not amplitude flapping at frame rate
    crossings = np.sum(np.diff((jaw > jaw.mean()).astype(int)) != 0) / 2 / (len(jaw) / 25)
    assert 1.5 < crossings < 8
    after = [p for t, p in fr if t > end + 0.30]
    assert all(p["jaw_open"] < 0.04 for p in after), "mouth closes after speech"


def test_speaking_state_without_audio_keeps_mouth_closed():
    e = make_engine()
    e.set_state("Speaking", t=0)
    fr = run_frames(e, 0, 3)
    assert max(p["jaw_open"] for _, p in fr) < 0.02
    assert e.diag.audio_without_speaking == 0


def test_bargein_closes_mouth_and_listens_within_150ms(speech):
    pcm, sr, _ = speech
    e = make_engine()
    e.set_state("Speaking", t=0)
    e.speak(pcm, sr, t=0)
    # find a moment mid-answer where the mouth is clearly open
    fr = run_frames(e, 0, 1.2)
    k = 1.2
    while e.frame(k)["jaw_open"] < 0.3:
        k += 0.04
    t_stop = k
    e.stop(t=t_stop)
    e.set_state("Listening", t=t_stop)
    target = STATE_EXPR[VoiceState.LISTENING][IDX["brow_inner_up"]]
    t_closed = t_listen = None
    t = t_stop
    while t < t_stop + 0.5:
        t += 0.04
        p = e.frame(t)
        if t_closed is None and p["jaw_open"] < 0.05:
            t_closed = t - t_stop
        if t_listen is None and p["brow_inner_up"] > 0.8 * target:
            t_listen = t - t_stop
    assert t_closed is not None and t_closed <= 0.150, t_closed
    assert t_listen is not None and t_listen <= 0.150, t_listen
    assert np.abs(e.pull_audio(t_stop + 0.01, 4800)).max() == 0, "no audio after stop"


def test_speech_end_settles_over_300ms_without_snap(speech):
    pcm, sr, _ = speech
    e = make_engine()
    e.set_state("Speaking", t=0)
    e.speak(pcm, sr, t=0)
    end = utter_end(e)
    run_frames(e, 0, end)
    e.set_state("Ready", t=end)
    fr = run_frames(e, end, end + 1.0)
    brow = np.array([p["brow_outer_up"] for _, p in fr])
    steps = np.abs(np.diff(brow))
    assert steps.max() < 0.03, "no snap"
    jaw = np.array([p["jaw_open"] for _, p in fr])
    assert jaw[int(0.4 * 25):].max() < 0.04


def test_blinks_varied_2_to_6_s():
    e = make_engine(seed=3)
    e.set_state("Ready", t=0)
    run_frames(e, 0, 300)
    h = np.array(e.blink.history)
    iv = np.diff(h)
    singles = iv[iv > 0.5]
    assert 45 <= len(h) <= 160
    assert singles.min() >= 1.15 and singles.max() <= 6.05
    assert singles.std() / singles.mean() > 0.15, "intervals must vary"
    assert np.mean((singles >= 2) & (singles <= 6)) > 0.85


def test_idle_alive_and_non_repeating():
    e = make_engine(seed=11)
    e.set_state("Ready", t=0)
    fr = run_frames(e, 0, 300)
    yaw = np.array([p["head_yaw"] for t, p in fr if t >= 10])
    gx = np.array([p["gaze_x"] for t, p in fr if t >= 10])
    assert yaw.std() > 0.004 and gx.std() > 0.01, "idle must move"
    y = (yaw - yaw.mean()) / yaw.std()
    n = len(y)
    # slow drift is correlated over a few seconds by design; a *loop* would show a
    # renewed autocorrelation peak at its period. Look for one from 8 s to 120 s.
    ac = [np.dot(y[:-L], y[L:]) / (n - L) for L in range(200, 3000, 5)]
    assert max(ac) < 0.5, f"periodic idle detected (max autocorr {max(ac):.2f})"
    # identical seeds reproduce; different seeds differ (seeded variation)
    e2 = make_engine(seed=12)
    e2.set_state("Ready", t=0)
    y2 = np.array([p["head_yaw"] for t, p in run_frames(e2, 0, 60)])
    assert not np.allclose(y2, [p["head_yaw"] for t, p in fr[:len(y2)]])


def test_listening_and_thinking_are_distinct():
    def stats(state, seed):
        e = make_engine(seed=seed)
        e.set_state(state, t=0)
        fr = run_frames(e, 0, 30)
        g = np.array([math.hypot(p["gaze_x"], p["gaze_y"]) for t, p in fr if t > 1])
        return np.mean(g < 0.06), np.mean([p["brow_furrow"] for t, p in fr if 0.3 < t < 2])
    contact_l, furrow_l = stats("Listening", 1)
    contact_t, furrow_t = stats("Thinking", 1)
    assert contact_l > 0.7 > contact_t + 0.3
    assert furrow_t > furrow_l + 0.05


def test_listening_nods_on_phrase_boundaries():
    e = make_engine(seed=2)
    e.set_state("Listening", t=0)
    run_frames(e, 0, 1)
    nods = 0
    for k in range(10):
        t = 1 + k * 2.5
        e.user_phrase_boundary(t=t)
        fr = run_frames(e, t, t + 2.5)
        nods += max(p["head_pitch"] for _, p in fr[:15]) - fr[0][1]["head_pitch"] > 0.025
    assert 3 <= nods <= 10


def test_affect_only_when_signalled_and_bounded(speech):
    pcm, sr, _ = speech
    for markers, expect in ((None, "neutral"), (["greeting"], "warm"), (["fault"], "serious")):
        e = make_engine()
        e.set_state("Speaking", t=0)
        e.speak(pcm, sr, markers=markers, t=0)
        fr = run_frames(e, 0, 2.5)
        smile = max(p["smile"] for _, p in fr)
        furrow = max(p["brow_furrow"] for _, p in fr)
        if expect == "neutral":
            assert smile < 0.12 and furrow < 0.05
        if expect == "warm":
            assert 0.12 < smile <= 0.32
        if expect == "serious":
            assert 0.08 < furrow <= 0.25 and smile < 0.08


def test_identity_and_framing_stable_0_60_300s():
    from chip_face.render import ProceduralRenderer
    r = ProceduralRenderer(640, 360)
    e = make_engine(seed=5, renderer=r)
    e.set_state("Ready", t=0)
    samples = {}
    for k in range(0, 300 * 25 + 1):
        t = k / 25
        p = e.frame(t)
        if k in (0, 60 * 25, 300 * 25):
            samples[k // 25] = (r.render(p), p)
    # head pose stays centred (no accumulated drift)
    for s, (img, p) in samples.items():
        assert abs(p["head_yaw"]) < 0.08 and abs(p["head_tx"]) < 0.03
    # skin colour in the cheek region constant
    cols = [img[150:200, 290:350].reshape(-1, 3).mean(0) for img, _ in samples.values()]
    assert np.ptp(np.array(cols), axis=0).max() < 12


def test_black_frames_are_detected():
    class Black:
        width, height = 320, 180
        def render(self, p, badge=None):
            return np.zeros((180, 320, 3), np.uint8)
    e = make_engine(renderer=Black())
    e.set_state("Ready", t=0)
    run_frames(e, 0, 2, render=True)
    s = e.diag.snapshot()
    assert s["black_while_live"] > 0 and s["frames_content_ok"] == 0
    assert s["black_intervals"], "an open black interval must be reported"


def test_render_fault_falls_back_to_still_with_reason():
    class Faulty:
        width, height = 640, 360
        n = 0
        def render(self, p, badge=None):
            self.n += 1
            if self.n > 10:
                raise RuntimeError("CUDA error: out of memory")
            from chip_face.render import ProceduralRenderer
            return ProceduralRenderer(640, 360).render(p)
    events = []
    e = make_engine(renderer=Faulty())
    e.on_health = events.append
    e.set_state("Ready", t=0)
    run_frames(e, 0, 2, render=True)
    s = e.diag.snapshot()
    assert s["health"] == "degraded" and "render_fault" in s["health_reason"]
    assert s["black_frames"] == 0 and s["frames_content_ok"] == s["frames_sampled"]
    assert events and events[0]["show_state"] == "Paused"


def test_gpu_pressure_degrades_honestly():
    from chip_face.render import ProceduralRenderer
    class Slow(ProceduralRenderer):
        def render(self, p, badge=None):
            time.sleep(0.036)
            return super().render(p, badge)
    e = make_engine(renderer=Slow(320, 180))
    e.set_state("Ready", t=0)
    run_frames(e, 0, 1.5, render=True)
    assert e.diag.health == "degraded" and e.diag.health_reason.startswith("gpu_pressure")


def test_tts_alignment_path_closes_lips_on_m():
    e = make_engine()
    sr = 22050
    al = [("_", 4410), ("m", 1764), ("ɑ", 3528), ("m", 1764), ("ə", 2646), ("_", 4410)]
    n = sum(a[1] for a in al)
    pcm = (np.sin(np.arange(n) * 2 * np.pi * 140 / sr) * 8000).astype(np.int16)
    e.set_state("Speaking", t=0)
    e.speak(pcm, sr, t=0, alignments=al)
    assert e.queue[0].source == "tts_alignment"
    st = e.queue[0].start_t
    fr = run_frames(e, 0, st + n / sr)
    def at(sec):
        return min(fr, key=lambda x: abs(x[0] - (st + sec)))[1]
    def opening(p):  # visible lip aperture: jaw opening not cancelled by the lip seal
        return p["jaw_open"] * (1 - p["lip_close"])
    assert at(0.22)["lip_close"] > 0.6            # first m (0.20-0.28 s): lips sealed
    assert opening(at(0.22)) < 0.12
    assert opening(at(0.34)) > 0.25               # ɑ (0.28-0.44 s): open, reduced by flanking m
    assert opening(at(0.46)) < 0.12               # second m (0.44-0.52 s)


def test_lip_sync_offset_under_80ms(speech):
    pcm, sr, _ = speech
    e = make_engine()
    e.set_state("Speaking", t=0)
    t = 0.0
    for rep in range(3):
        e.speak(pcm, sr, t=t)
        end = utter_end(e)
        run_frames(e, t, end + 0.3, render=True)
        t = end + 0.3
    off = e.diag.lip_sync_offset_ms()
    assert off is not None and abs(off) < 80, off


def test_first_frame_under_1s():
    t0 = time.perf_counter()
    e = make_engine()
    e.set_state("Ready", t=0)
    rgb, _ = e.render(0.0)
    dt = time.perf_counter() - t0
    assert dt < 1.0
    assert e.diag.snapshot()["frames_content_ok"] == 1


def test_two_sessions_teardown_no_growth(speech):
    pcm, sr, _ = speech
    def session():
        e = make_engine()
        e.set_state("Ready", t=0)
        e.set_state("Speaking", t=0.5)
        e.speak(pcm, sr, t=0.5)
        run_frames(e, 0, 6, render=True)
        e.close()
        assert not e.queue and not e.by_id
    session()  # warm-up (imports, caches)
    tracemalloc.start()
    session()
    a = tracemalloc.take_snapshot()
    session()
    b = tracemalloc.take_snapshot()
    tracemalloc.stop()
    growth = sum(s.size_diff for s in b.compare_to(a, "filename"))
    assert growth < 512 * 1024, f"python heap grew {growth} bytes between sessions"
