"""Ground-truth phoneme timing from espeak-ng (ctypes, phoneme events).

espeak-ng is used ONLY as a test oracle on this dev box: it gives audio plus
the exact phoneme it was synthesizing at each millisecond, so the audio->viseme
front end can be scored against truth. Not part of the shipped engine.
"""
from __future__ import annotations
import ctypes as C
import numpy as np

lib = C.CDLL("libespeak-ng.so.1")


class _ID(C.Union):
    _fields_ = [("number", C.c_int), ("name", C.c_char_p), ("string", C.c_char * 8)]


class EVENT(C.Structure):
    _fields_ = [("type", C.c_int), ("unique_identifier", C.c_uint), ("text_position", C.c_int),
                ("length", C.c_int), ("audio_position", C.c_int), ("sample", C.c_int),
                ("user_data", C.c_void_p), ("id", _ID)]


CB = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.POINTER(EVENT))
_audio: list[np.ndarray] = []
_events: list[tuple[int, str]] = []


@CB
def _cb(wav, n, ev):
    if n > 0:
        _audio.append(np.ctypeslib.as_array(wav, shape=(n,)).copy())
    i = 0
    while ev[i].type != 0:
        if ev[i].type == 7:  # espeakEVENT_PHONEME
            _events.append((ev[i].audio_position, ev[i].id.string.decode("ascii", "replace")))
        i += 1
    return 0


SR = lib.espeak_Initialize(1, 500, None, 1)  # RETRIEVAL, phoneme events
lib.espeak_SetSynthCallback(_cb)
lib.espeak_SetVoiceByName(b"en-us")

# espeak mnemonics -> viseme
PH2VIS = {}
for ph, v in [("p b m", "PP"), ("f v", "FF"), ("T D", "TH"), ("t d t# d#", "DD"), ("k g N", "kk"),
              ("tS dZ S Z", "CH"), ("s z", "SS"), ("n l n- l- L", "nn"), ("r r- R 3 3: 3:r", "RR"),
              ("w W", "ou"), ("a A aI aU 0 V A: A@ a#", "aa"), ("E e eI E@ e@ @ @2 @5 a2 I2", "E"),
              ("I i i: i@ j", "ih"), ("O O: oU o O@ OI o@ 0@", "oh"), ("u: U u U@", "ou"),
              ("_ _: _! _;", "sil")]:
    for p in ph.split():
        PH2VIS[p] = v


def synth(text: str, rate: int = 165, pitch: int = 50, voice: str = "en-us") -> tuple[np.ndarray, int, list[tuple[float, str]]]:
    _audio.clear()
    _events.clear()
    lib.espeak_SetVoiceByName(voice.encode())
    lib.espeak_SetParameter(1, rate, 0)   # espeakRATE
    lib.espeak_SetParameter(3, pitch, 0)  # espeakPITCH
    b = text.encode()
    lib.espeak_Synth(b, len(b) + 1, 0, 1, 0, 0, None, None)
    lib.espeak_Synchronize()
    pcm = np.concatenate(_audio) if _audio else np.zeros(0, np.int16)
    return pcm, SR, [(ms / 1000.0, ph) for ms, ph in _events]


def oracle_posteriors(events, n_frames: int, hop: float = 0.01, n_vis: int = 15) -> tuple[np.ndarray, list[str]]:
    from chip_face.visemes import V
    P = np.zeros((n_frames, n_vis), np.float32)
    labels = ["sil"] * n_frames
    ev = sorted(events)
    for k, (t0, ph) in enumerate(ev):
        t1 = ev[k + 1][0] if k + 1 < len(ev) else n_frames * hop
        vis = PH2VIS.get(ph.strip(), PH2VIS.get(ph.strip().rstrip(":"), None))
        if vis is None:
            continue  # h, glottal etc: keep neighbour/silence default
        a, b = int(t0 / hop), min(n_frames, int(t1 / hop))
        for i in range(a, b):
            labels[i] = vis
    for i, l in enumerate(labels):
        P[i, V[l]] = 1
    return P, labels
