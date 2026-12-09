# CHIP face: facial gesture algorithm (WO-139, "Nora-class")

**Status (2026-12-09):** the gesture engine, its learned viseme layer, diagnostics,
fallback and WebRTC tracks are built and tested on CPU in this container. The
photoreal renderer adapter (LivePortrait motion space) is written but **has not been
run**: there is no GPU and no model weights here. Every number below was measured
in this container with the procedural test renderer, not on the L40S.

---

## 1. Architecture: split the brain from the renderer

```
 session service (aiohttp + aiortc, owns the "chip" channel + voice state)
   │  on_state(Ready/Listening/Thinking/Speaking/…)   on_stop()   on_user_segment()
   │  on_tts_begin/chunk/end(Piper PCM [+ phoneme alignments], tone markers)
   ▼
 ┌──────────────────────── Layer A: gesture brain (CPU, deterministic) ──────────────┐
 │ phonetic front end ─► viseme posteriors ─► coarticulation ─► articulator springs  │
 │   (TTS alignments ▸ learned net ▸ knowledge-based DSP: first one available wins)  │
 │ state behaviour (listen/think/speak) · bounded affect · procedural life (blink,  │
 │ gaze, head drift, breath, micro-expr) · barge-in fast path                        │
 │                     ─► FaceParams: 23-dim Facial Action vector @ 25 fps           │
 └───────────────────────────────────────────────────────────────────────────────────┘
   ▼
 Layer B: renderer (swappable)   LivePortraitRenderer (L40S, photoreal)
                                 ProceduralRenderer (CPU test double)
                                 StillRenderer (Off/Unavailable/degraded: real picture + honest badge)
   ▼
 diagnostics (content-verified frames, pixel-level lip-sync estimate, health) ─► session log
   ▼
 FaceMediaSource ─► FaceVideoTrack / FaceAudioTrack (one clock) ─► existing relay
```

Why split it this way:

* **Controllability and honesty.** End-to-end audio→video models (MuseTalk, Ditto,
  Hallo, …) pick their own head motion and expression. They cannot be told "you are
  Thinking now" or "the user barged in, close the mouth within 150 ms". An explicit
  gesture layer can, and it is testable frame by frame.
* **Identity can't drift.** The renderer only gets expression and pose deltas on top of
  one fixed source portrait. Appearance is extracted once per process.
* **The renderer can be swapped.** If a better open renderer appears, only Layer B changes.

## 2. Research summary: what exists and what it costs

| Component | License (as checked 2026-12-09) | Real time? | Verdict |
|---|---|---|---|
| LivePortrait (KwaiVGI): implicit-keypoint warping, eye/lip retargeting | Code + weights MIT. **Default InsightFace detector is non-commercial.** | Paper reports ~12.8 ms/frame (RTX 4090) | **Chosen renderer.** Drop the detector: CHIP has one fixed portrait, so crop it once (by hand or with MediaPipe, Apache-2.0). |
| Ditto (antgroup): motion-space diffusion on LivePortrait's space, streaming | Apache-2.0 (code); check the bundled weights | Yes, streaming, low first-frame delay | Optional later: a learned "speaking style" prior blended into Layer A. Not on the critical path. |
| JoyVASA: audio→LivePortrait motion | MIT code; inherits the InsightFace caveat | Not real time per its authors | No |
| MuseTalk: mouth inpainting at 256×256 | Code MIT; weight license unclear (model card says creativeml-openrail-m) | 30 fps+ on V100 | No: re-renders only the mouth over a base video, which fights idle/head motion; weight license unclear |
| Wav2Lip | Non-commercial | — | Excluded by the $0/OSS constraint |
| wav2vec2-lv-60-espeak-cv-ft (phoneme CTC) | Apache-2.0 | GPU yes | Optional neural phoneme front end (same interface as §3.2) |
| Piper (OHF-Voice/piper1-gpl, the maintained line) | **GPL-3.0-or-later**; original rhasspy/piper is MIT but archived (Oct 2025). espeak-ng phonemizer is GPL either way | — | **Flag for Matt:** check which Piper the stack runs. The face does not link Piper; it only consumes PCM and, optionally, alignments over the service boundary. |

Key finding: **piper-tts ≥ 1.3 exposes sample-exact phoneme alignments.** Load with
`PiperVoice.load(..., include_alignments=True)`; each `AudioChunk` then carries
`phoneme_alignments`. The patch just exposes the model's `w_ceil` duration tensor as an
output. With these, mouth shapes come from the exact phoneme being spoken at each sample,
so nothing has to be guessed from audio. This needs the `onnx` package (Apache-2.0). On
the archived MIT Piper, the same tensor can be exposed in your own code with
onnx + onnxruntime.

## 3. The algorithm

### 3.1 Facial Action vector (`params.py`)
There are 23 parameters. Articulators: jaw_open, lip_close, lip_round, lip_spread,
upper_lip_raise, lower_lip_tuck, teeth_show, tongue_show. Expression: smile, brow_inner_up,
brow_outer_up, brow_furrow, eye_squint, blink_l/r. Gaze x/y. Head pitch/yaw/roll/tx/ty.
Breath. Hard limits cap every parameter, so no sum of layers can produce an "actor" face.

### 3.2 Phonetic front end (`audio_features.py`)
The speech is analysed on a 10 ms hop with a 25 ms window at 16 kHz. Four analysis frames
make one 40 ms video frame, so closures and releases are placed with sub-frame timing.
Features: energy relative to the running peak, energy-normalised autocorrelation voicing,
ZCR, energy above 4 kHz and below 500 Hz, spectral centroid, F1/F2 from LPC roots (order 14),
and spectral flux for bursts.

### 3.3 Viseme posteriors: three sources, best one wins
1. **TTS alignments** (`phonemes.py`): IPA → viseme table. h and stress marks are
   *transparent*: they take the shape of the next phoneme, as h does in real speech.
2. **Learned model** (`learned.py`), the trainable layer: an MLP over ±50 ms of stacked
   features (99 inputs, then 96 and 96 tanh units, then a 15-way softmax, ~20k parameters).
   It is pure numpy for both training and inference. Labels cost nothing: Piper
   alignments on en_US-joe-medium give unlimited speech in exactly the production voice.
3. **Knowledge-based classifier** (`visemes.py`): acoustic phonetics with no weights.
   Vowels are placed in log-F1/F2 space (male prototypes). Fricatives are split by centroid
   (s > ʃ > f/θ). Nasal murmur is detected as a low-band-dominant energy dip. Stop closures
   get their place of articulation from the spectrum of the *following* burst, which
   requires lookahead.

### 3.4 Coarticulation
This is Cohen & Massaro's (1993) dominance model, generalised to soft posteriors:

    x_j(t) = Σ_τ Σ_v P̃[τ,v]·D_vj(t−τ)·T[v,j]  /  Σ_τ Σ_v P̃[τ,v]·D_vj(t−τ)
    D_vj(Δ) = a_vj · exp(−θ_v(Δ)·|Δ|),  θ differs for anticipation vs carry-over

* Bilabial seal, labiodental tuck and the jaw for open vowels have high dominance, so
  those targets are always reached. Alveolars and velars have low dominance and borrow
  their lip shape from their neighbours.
* Lip rounding has a slow anticipation rate (~200 ms), so the lips start rounding during
  the "s" of "soon".
* Posteriors are sharpened (P̃ ∝ P²) before blending. Without this, a small uncertain PP
  probability would borrow the closure's large dominance and close the lips on vowels.
  Measured: this failure caused a 40%+ false-closure rate before the fix.

### 3.5 Articulator dynamics
A critically damped spring per parameter, using the **exact closed-form update**
(x(t) = target + (c1 + c2·t)·e^{−ωt}). An explicit integrator went unstable at the fast
barge-in setting; a test caught it. Settling times: mouth 90 ms, mouth on stop 60 ms,
expression 300 ms, expression inside a barge-in window 100 ms. A 20 ms evaluation lead
compensates for the spring's group delay.

### 3.6 Lookahead without losing sync
The engine plays the audio *and* draws the mouth, so it can delay an utterance's playout
by `lookahead_s` (120 ms) after its first audio arrives. That gives coarticulation and
burst-labelling their future context with zero A/V offset. Piper renders sentences faster
than real time, so in practice the whole sentence is already buffered. If audio arrives
too slowly, the mouth falls back to causal behaviour and `lookahead_starved_frames` counts it.

### 3.7 Procedural life (`idle.py`)
* **Blinks:** a renewal process with truncated-lognormal intervals of 2–6 s (mean
  ~3.6 s). 15% are double blinks. Each blink closes in 70 ms, holds 30 ms and opens in
  160 ms, with a 0–12 ms left/right lag. There is a 1.2 s refractory period, and extra
  blinks are triggered by big saccades and by speech ends.
* **Gaze:** lognormal fixation times and main-sequence saccades (21 ms + 2.2 ms/deg).
  Eye-contact probability and aversion point depend on state. Speakers often look away
  at the start of a turn (Kendon 1967); that is a 50% look-away when Speaking starts.
* **Head:** an Ornstein–Uhlenbeck process (dominant) plus sway oscillators at
  golden-ratio periods whose phases random-walk. No period repeats, which is verified by
  autocorrelation over 8–120 s lags. Small speech-coupled nods on energy accents.
* **Breath:** a per-cycle jittered period (3.6–5.2 s) with a short inhale and long
  exhale; it drives the shoulders and slightly lifts the head.
* **Micro-expressions:** slow OU noise on smile and brow, at small amplitude.

### 3.8 State behaviour (`behavior.py`): the face follows the service, never leads it
* **Listening:** immediate eye contact, raised inner brows, slight head tilt, nods at the
  user's phrase boundaries (from Faster-Whisper segments; 65% probability, ≥ 2 s apart).
* **Thinking:** gaze averted up and to one side, chosen per episode. A brow furrow that
  decays from 0.12 to 0.05 over ~1.2 s. Lips pressed.
* **Speaking:** engaged face, mouth driven by §3.3–3.5, brow and head beats on accents.
* **Off / Unavailable:** still portrait with the reason badge. **Paused:** half the idle
  amplitude, with a badge.
* **Honesty rules:**
  * The mouth only ever moves for audio that is actually playing.
  * Speaking with no audio keeps the mouth closed.
  * Audio arriving outside the Speaking state is counted (`audio_without_speaking_state`).
  * `FaceBridge.speaking_audio_active()` lets the service end Speaking on real playout
    rather than on a timer.

### 3.9 Affect
Affect comes only from tone markers the service sends (greeting / good_news → warm;
alarm / fault / warning → serious; serious wins if both). Amplitude is fixed and small
(warm: smile 0.20, eye squint 0.08). It rises over 0.4 s while speaking and fades over
1.5 s after. The engine never runs its own sentiment analysis.

### 3.10 Barge-in
`stop()` does three things:
1. Cuts the playing utterance at that instant and drops queued ones. Their later chunks
   are ignored.
2. Switches the mouth spring to its 60 ms setting.
3. Opens a 400 ms window in which the next state change uses the 100 ms expression setting.

### 3.11 Stream discipline (`rtc.py`)
* One render clock per session. A late viewer's track returns the *current* frame
  immediately.
* A new sender has a fresh encoder, so it starts on a keyframe. aiortc's RTCRtpSender
  already turns RTCP PLI and FIR into a forced keyframe; `instrument_sender()` counts
  those requests into diagnostics.
* Audio pts are 48 kHz samples and video pts are 90 kHz; both are derived from the same
  session clock.
* The loopback was tested with both VP8 and H.264, so there are no codec traps.

### 3.12 Proof and failure honesty (`diagnostics.py`)
* Every 5th frame is luma-checked: mean and non-dark ratio. A black frame counts as black,
  and `black_while_live` counts black frames while the state claims a live state.
* The lip-sync offset is cross-correlated between the audio envelope and the **mouth
  aperture measured in rendered pixels**, not the requested parameters.
* The watchdog switches to the still portrait when the renderer throws
  (`render_fault:<type>`) or stays over its 32 ms budget for 25 frames
  (`gpu_pressure:render_Nms`). It then emits
  `{"health": "degraded", "show_state": "Paused", "reason": …}` and probes recovery every 10 s.

## 4. Measurements (this container, CPU, procedural renderer)

| Requirement | Target | Measured | How |
|---|---|---|---|
| First visible frame | < 1 s after connect | 36 ms engine create → first verified frame; **83–122 ms** first decoded frame over real WebRTC loopback, signalling + ICE included | `bench/run_acceptance.py`, `tests/test_rtc.py` |
| Late joiner sees a picture | within 1 frame of media | first decoded frame non-black, 47–82 ms after connect | `tests/test_rtc.py` (VP8 + H.264) |
| Speech-to-lip offset | < 80 ms | −21 ms (video slightly ahead) from rendered pixels; frame-quantised estimate | diagnostics `lip_sync_offset_ms` |
| Stop → mouth closed | < 150 ms | ≤ 40 ms (20 random stop points, 40 ms frame resolution) | `stop_latency_trials` |
| Stop → listening face | < 150 ms | ≤ 40 ms | same |
| Speech end → idle | ~300 ms, no snap | mouth closed within 400 ms; max brow step 0.03/frame | `test_speech_end_settles…` |
| Blinks | 2–6 s, varied | 18 in 60 s; single-blink intervals 2.2–4.9 s plus doubles | `idle_60s` |
| No visible loop | — | max autocorrelation of head yaw < 0.5 at 8–120 s lags | `test_idle_alive_and_non_repeating` |
| Identity / framing | 0 / 60 / 300 s | cheek RGB within ±3 levels; head centred (\|yaw\| < 0.03 rad) | `out/identity_*.png` |
| Black frames while live | 0 | 0 of 130 sampled (scripted 26 s session) | report.json |
| Sustained 25 fps @ 1280×720 | yes | render p50 10 ms / p95 15 ms (CPU); 25 fps decoded over WebRTC | bench + loopback |
| Session teardown | no growth | RSS 141.1 → 141.5 MB over 5 more sessions after warm-up; Python heap growth < 512 KB between sessions | `memory_two_sessions`, `test_two_sessions…` |

Viseme front end, scored against espeak-ng's own phoneme timing (8 held-out sentences,
~2,200 frames):

| Source | 15-class top-1 | 6 articulatory groups | bilabial closures hit | false closures | r(jaw) | r(lip_close) | r(round) | r(spread) |
|---|---|---|---|---|---|---|---|---|
| Knowledge-based DSP | 0.40 | 0.54 | 24/30 | 0.40 | 0.57 | 0.14 | 0.53 | 0.74 |
| Learned MLP (trained on espeak) | **0.81** | **0.84** | **30/30** | **0.12** | **0.89** | **0.80** | **0.83** | **0.93** |
| (oracle false-closure rate, from natural anticipatory closure) | | | | 0.11 | | | | |

**Read these with care.** The learned model was trained and tested on espeak voices:
unseen sentences, but the same synthesiser family. They prove the pipeline, not
production quality on Joe. Production numbers require retraining on Piper/Joe with
alignment labels (§5, step 2). The knowledge-based path is only the last-resort fallback.

## 5. To finish on the L40S box (in order)

1. **Check the Piper version.** If it is piper-tts ≥ 1.3, set `include_alignments=True`
   and pass `chunk.phoneme_alignments` as `(phoneme, num_samples)` to
   `FaceBridge.on_tts_chunk`. This is the most accurate path and costs nothing.
   Confirm the GPL-3.0 position with Matt.
2. **Retrain the learned model on Joe.** Synthesise 2–5 k domain sentences with
   alignments, label them with `alignment_posteriors(...).argmax(1)`, and run
   `LearnedVisemeModel.fit`. Re-score with `bench/eval_visemes.py`, swapping in Piper as
   the synth. This takes minutes on CPU.
3. **Photoreal renderer.** Pin a LivePortrait commit, verify each `# LP-API` call in
   `render/liveportrait_adapter.py`, crop the chip_machinist portrait once, and fit
   `MotionBasis` from a calibration clip of labelled visemes and expressions. Then measure
   render ms alongside vLLM, add a feathered paste-back mask, and consider TensorRT if
   p95 > 32 ms.
4. **Swap renderers.** Replace `ProceduralRenderer` with `LivePortraitRenderer` and build
   `StillRenderer` from the real portrait. Rerun `bench/run_acceptance.py` and
   `tests/test_rtc.py` *on the box*, then run the in-app acceptance (phone width, signed
   in). Those are the numbers that count.

## 6. Not done / known limits
* There is no photoreal output yet; the adapter is unverified.
* Real PLI/FIR packets were not injected in the loopback. The test calls the sender's
  keyframe hook directly; aiortc's handling of real PLI/FIR is aiortc's own code.
* Audio underrun inserts silence; the playout timeline does not pause. This is counted
  in diagnostics.
* m and n cannot be told apart from audio. Alignments fix this; the learned model mostly
  does on espeak.
* Gaze in the procedural renderer is subtle (small pixel scale); it is a test double.

## Sources
* LivePortrait license and InsightFace caveat: https://huggingface.co/KwaiVGI/LivePortrait/raw/main/README.md, https://replicate.com/fofr/live-portrait/readme
* Ditto (Apache-2.0, streaming): https://github.com/antgroup/ditto-talkinghead, https://arxiv.org/html/2411.19509v3
* MuseTalk: https://github.com/TMElyralab/MuseTalk, https://huggingface.co/TMElyralab/MuseTalk/blob/main/README.md, https://arxiv.org/abs/2410.10122v2
* wav2vec2 phoneme model (Apache-2.0): https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft
* Piper license history: https://github.com/OHF-Voice/piper1-gpl/releases, https://www.promptquorum.com/power-local-llm/piper-tts-review
* JoyVASA / LivePortrait-audio projects: https://github.com/Hekenye/LivePortrait-AudioDriven, https://pkg.go.dev/github.com/plexusone/omniavatar-core/providers/liveportrait-joyvasa
* Survey lists: https://github.com/harlanhong/awesome-talking-head-generation, https://github.com/Kedreamix/Awesome-Talking-Head-Synthesis
* Cohen, M. M. & Massaro, D. W. (1993), *Modeling coarticulation in synthetic visual speech*; Kendon, A. (1967), *Some functions of gaze-direction in social interaction*.
