# chip_face

This is the audio-driven facial gesture engine for CHIP (WO-139). Speech audio and
voice state go in; a living, state-honest face comes out as a WebRTC stream. It is a
drop-in renderer behind the existing session service.

Read `docs/DESIGN.md` first. It covers the research, the algorithm, measurements, and
what remains for the L40S box.

```
chip_face/
  params.py            23-dim Facial Action vector (brain <-> renderer contract)
  audio_features.py    phonetic DSP front end (10 ms hop)
  visemes.py           knowledge-based viseme posteriors + dominance coarticulation
  learned.py           trainable viseme network (numpy)
  phonemes.py          Piper IPA alignments -> visemes
  idle.py              blinks, gaze saccades, head drift, breathing, micro-expressions
  behavior.py          voice states, bounded affect, springs, nods
  engine.py            FaceEngine: clock, playout, layers, watchdog, teardown
  diagnostics.py       content-verified frames, pixel lip-sync estimate, health
  rtc.py               aiortc tracks on one clock, keyframe instrumentation
  bridge.py            hooks the session service calls (no protocol changes)
  render/              procedural (CPU), still (fallback), liveportrait_adapter (GPU, unverified)
models/visemes_espeak.npz   learned model trained on espeak (dev only; retrain on Joe)
bench/                 espeak oracle, viseme eval, training, acceptance run
tests/                 acceptance tests incl. real WebRTC loopback
out/                   demo.mp4, identity frames, report.json (from bench/run_acceptance.py)
```

```bash
pip install -r requirements.txt          # + apt-get install espeak-ng (test speech/oracle only)
python -m pytest -q                      # 21 tests
python bench/train_visemes.py            # retrain learned model (dev oracle)
python bench/run_acceptance.py           # measurements + out/demo.mp4
```

Integration sketch (session service):

```python
from chip_face import FaceEngine, EngineConfig
from chip_face.render import StillRenderer
from chip_face.rtc import FaceMediaSource, FaceVideoTrack, FaceAudioTrack, instrument_sender
from chip_face.bridge import FaceBridge

engine = FaceEngine(renderer, EngineConfig(viseme_model="models/visemes_joe.npz"),
                    still_renderer=StillRenderer(portrait), on_health=log_health)
source = FaceMediaSource(engine); await source.start()
bridge = FaceBridge(engine, source.now)
sender = pc.addTrack(FaceVideoTrack(source)); pc.addTrack(FaceAudioTrack(source))
instrument_sender(sender, engine.diag)
# existing handlers call: bridge.on_state(...), bridge.on_tts_begin/chunk/end(...),
# bridge.on_stop(), bridge.on_user_segment(); log bridge.diagnostics() periodically
# teardown: final = await source.stop()
```
