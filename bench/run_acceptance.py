"""Scripted acceptance run on the CPU dev renderer. Writes out/report.md, out/report.json,
out/demo.mp4 (with audio), and identity frames at 0/60/300 s. Measures, does not assert."""
import sys, os, json, time, subprocess, wave, gc
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "bench"))
import numpy as np
from PIL import Image
from espeak_truth import synth
from chip_face import FaceEngine, EngineConfig
from chip_face.render import ProceduralRenderer, StillRenderer
from chip_face.diagnostics import rss_mb
from chip_face.params import IDX

OUT = os.path.join(ROOT, "out")
MODEL = os.path.join(ROOT, "models", "visemes_espeak.npz")
FPS = 25


def new_engine(seed=42):
    r = ProceduralRenderer(1280, 720)
    return FaceEngine(r, EngineConfig(seed=seed, viseme_model=MODEL), still_renderer=StillRenderer.from_renderer(r))


def scripted_session(record=True):
    """Ready -> user asks (Listening + nods) -> Thinking -> Speaking (warm) -> Ready ->
    second answer interrupted -> Listening -> Ready -> idle."""
    e = new_engine()
    a1, sr, _ = synth("I work for CNC Insight. We help machine shops run smarter, every single day.")
    a2, _, _ = synth("The coolant pressure on machine four dropped below the minimum, so please check the pump and the filter before")
    timeline = []
    m = {}
    frames_dir = os.path.join(OUT, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    audio = []
    T_END = 26.0
    ev = [(0.0, "state", "Connecting"), (0.6, "state", "Ready"),
          (3.0, "state", "Listening"), (3.8, "phrase", None), (5.1, "phrase", None),
          (5.6, "state", "Thinking"), (6.9, "state", "Speaking"), (6.9, "speak1", None),
          (None, "after1", None),
          (14.5, "state", "Listening"), (15.4, "state", "Thinking"), (16.0, "state", "Speaking"), (16.0, "speak2", None),
          (18.2, "stop", None), (21.0, "state", "Ready")]
    k_end = int(T_END * FPS)
    t_first_ready = None
    stop_t = None
    end1 = None
    proc = None
    if record:
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", "1280x720", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                 "-crf", "23", os.path.join(OUT, "video_only.mp4")], stdin=subprocess.PIPE)
    render_ms = []
    log = []
    pending = list(ev)
    for k in range(k_end):
        t = k / FPS
        while pending and pending[0][0] is not None and pending[0][0] <= t + 1e-9:
            at, kind, arg = pending.pop(0)
            if kind == "state":
                e.set_state(arg, t=t)
                if arg == "Ready" and t_first_ready is None:
                    t_first_ready = t
            elif kind == "phrase":
                e.user_phrase_boundary(t=t)
            elif kind == "speak1":
                e.speak(a1, sr, markers=["greeting"], t=t)
                end1 = e.queue[-1].start_t + e.queue[-1].duration
                pending.insert(0, (end1 + 0.05, "state", "Ready"))
                pending = sorted([p for p in pending if p[0] is not None], key=lambda x: x[0])
            elif kind == "speak2":
                e.speak(a2, sr, t=t)
            elif kind == "stop":
                e.stop(t=t)
                e.set_state("Listening", t=t)
                stop_t = t
        t0 = time.perf_counter()
        rgb, p = e.render(t)
        render_ms.append((time.perf_counter() - t0) * 1000)
        audio.append(e.pull_audio(t, 48000 // FPS))
        log.append((t, e.state.value, p.as_dict()))
        if proc:
            proc.stdin.write(rgb.tobytes())
        if stop_t is not None and "bargein_close_ms" not in m and p["jaw_open"] < 0.05:
            m["bargein_close_ms"] = round((t - stop_t) * 1000)
        if k in (int(3.4 * FPS), int(6.2 * FPS), int(8.5 * FPS), int(18.1 * FPS), int(18.3 * FPS)):
            Image.fromarray(rgb).save(os.path.join(frames_dir, f"t{t:05.2f}_{e.state.value}.png"))
    if proc:
        proc.stdin.close(); proc.wait()
        pcm = (np.clip(np.concatenate(audio), -1, 1) * 32767).astype(np.int16)
        wav = os.path.join(OUT, "audio.wav")
        with wave.open(wav, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000); w.writeframes(pcm.tobytes())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(OUT, "video_only.mp4"), "-i", wav,
                        "-c:v", "copy", "-c:a", "aac", "-shortest", os.path.join(OUT, "demo.mp4")], check=True)
        os.remove(os.path.join(OUT, "video_only.mp4")); os.remove(wav)
    # mouth closes after answer 1
    after = [(t, p) for t, s, p in log if end1 and t > end1]
    close_t = next((t for t, p in after if p["jaw_open"] < 0.04), None)
    m["answer_end_to_mouth_closed_ms"] = round((close_t - end1) * 1000) if close_t else None
    m["render_ms_p50"] = round(float(np.percentile(render_ms, 50)), 1)
    m["render_ms_p95"] = round(float(np.percentile(render_ms, 95)), 1)
    m["render_ms_max"] = round(float(np.max(render_ms)), 1)
    m["diagnostics"] = e.close()
    return m


def stop_latency_trials(n=20):
    """Barge-in: time from stop to mouth closed (<0.05) and to listening brow (80%), over random stop points."""
    a, sr, _ = synth("We help machine shops run smarter, every single day, on every machine we can reach.")
    rng = np.random.default_rng(0)
    close, listen = [], []
    from chip_face.behavior import STATE_EXPR, VoiceState
    tgt = STATE_EXPR[VoiceState.LISTENING][IDX["brow_inner_up"]] * 0.8
    for i in range(n):
        e = new_engine(seed=i)
        e.set_state("Speaking", t=0); e.speak(a, sr, t=0)
        ts = float(rng.uniform(0.5, 3.5))
        k = 0
        while k / FPS < ts:
            e.frame(k / FPS); k += 1
        ts = k / FPS
        e.stop(t=ts); e.set_state("Listening", t=ts)
        c = l = None
        for j in range(1, 20):
            p = e.frame(ts + j / FPS)
            if c is None and p["jaw_open"] < 0.05: c = j * 40
            if l is None and p["brow_inner_up"] >= tgt: l = j * 40
        close.append(c if c is not None else 999); listen.append(l if l is not None else 999)
        e.close()
    return {"stop_to_mouth_closed_ms_max": max(close), "stop_to_mouth_closed_ms_median": float(np.median(close)),
            "stop_to_listening_face_ms_max": max(listen), "trials": n,
            "note": "frame-quantized (40 ms): first frame at which the condition holds"}


def identity_samples():
    e = new_engine(seed=9)
    e.set_state("Ready", t=0)
    out = {}
    for k in range(0, 300 * FPS + 1):
        t = k / FPS
        if k in (0, 60 * FPS, 300 * FPS):
            rgb, p = e.render(t)
            Image.fromarray(rgb).save(os.path.join(OUT, f"identity_{int(t):03d}s.png"))
            cheek = rgb[330:400, 560:720].reshape(-1, 3).mean(0)
            out[f"{int(t)}s"] = {"cheek_rgb": [round(float(c), 1) for c in cheek], "head_yaw": round(p["head_yaw"], 4),
                                 "head_tx": round(p["head_tx"], 4)}
        else:
            e.frame(t)
    snap = e.close()
    blinks = None
    return out


def idle_60s():
    e = new_engine(seed=21)
    e.set_state("Ready", t=0)
    fr = [e.frame(k / FPS) for k in range(60 * FPS)]
    h = np.array(e.blink.history)
    yaw = np.array([p["head_yaw"] for p in fr])
    return {"blinks_in_60s": len(h), "blink_intervals_s": [round(float(x), 2) for x in np.diff(h)],
            "head_yaw_std_rad": round(float(yaw.std()), 4),
            "gaze_shifts_gt_4deg": int(np.sum(np.abs(np.diff([p["gaze_x"] for p in fr])) > 0.07))}


def memory_two_sessions():
    gc.collect(); r0 = rss_mb()
    scripted_session(record=False); gc.collect(); r1 = rss_mb()
    scripted_session(record=False); gc.collect(); r2 = rss_mb()
    return {"rss_before_mb": round(r0, 1), "rss_after_1_mb": round(r1, 1), "rss_after_2_mb": round(r2, 1),
            "growth_session2_mb": round(r2 - r1, 1)}


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.perf_counter()
    e = new_engine(); e.set_state("Ready", t=0); e.render(0.0)
    first_frame_ms = (time.perf_counter() - t0) * 1000
    e.close()
    rep = {"first_frame_after_engine_create_ms": round(first_frame_ms, 1)}
    rep["scripted_session"] = scripted_session()
    rep["barge_in"] = stop_latency_trials()
    rep["idle_60s"] = idle_60s()
    rep["identity"] = identity_samples()
    rep["memory"] = memory_two_sessions()
    from eval_visemes import run
    from chip_face.learned import LearnedVisemeModel
    rep["visemes_knowledge_based"] = run()
    rep["visemes_learned"] = run(LearnedVisemeModel.load(MODEL))
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=str)
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
