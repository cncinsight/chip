"""Phoneme -> viseme for TTS alignments.

Piper (piper-tts >= 1.3, `PiperVoice.load(..., include_alignments=True)`) returns
per-phoneme sample counts for every audio chunk (AudioChunk.phoneme_alignments).
When those are present, the face is driven by the exact phoneme the TTS was
speaking at each sample, and the audio classifier is only a fallback/cross-check.
Phonemes are espeak-ng IPA codepoints.
"""
from __future__ import annotations
import numpy as np
from .visemes import V, NV

_IPA = {}
for chars, vis in [
    ("p b m ɱ", "PP"), ("f v", "FF"), ("θ ð", "TH"), ("t d ɾ ʔ", "DD"), ("k ɡ g ŋ x", "kk"),
    ("ʃ ʒ tʃ dʒ ʧ ʤ", "CH"), ("s z", "SS"), ("n l ɫ ɬ ɲ", "nn"), ("ɹ r ɚ ɝ ɻ", "RR"),
    ("w ʍ u uː ʊ ɯ", "ou"), ("a ɑ ɑː æ ʌ ɐ aː", "aa"), ("ɛ e eː ə ᵻ ɘ ɜ ɜː", "E"),
    ("ɪ i iː j y", "ih"), ("ɔ ɔː o oː ɒ", "oh"),
    ("_ ^ $ . , ; : ! ? - … — #", "sil"),
]:
    for c in chars.split():
        _IPA[c] = vis
_IPA[" "] = "sil"
_TRANSPARENT = {"h", "ɦ", "ˈ", "ˌ", "ː", "̃", "̩"}  # take shape from neighbours


def ipa_to_viseme(ph: str) -> str | None:
    """Viseme name for one Piper/espeak IPA phoneme; None = coarticulatorily transparent."""
    if ph in _IPA:
        return _IPA[ph]
    core = "".join(c for c in ph if c not in _TRANSPARENT)
    if not core:
        return None
    if core in _IPA:
        return _IPA[core]
    return _IPA.get(core[0])


def alignment_posteriors(alignments, sr: int, hop_s: float = 0.01, edge_frames: int = 1) -> np.ndarray:
    """alignments: iterable of (phoneme, num_samples) in TTS sample rate.
    Returns [T, NV] posteriors on the 10 ms grid. Transparent phonemes (h, stress
    marks) inherit the following phoneme's viseme (h is shaped like its vowel)."""
    seq = []
    for ph, n in alignments:
        seq.append([ipa_to_viseme(ph), int(n)])
    nxt = "sil"
    for item in reversed(seq):
        if item[0] is None:
            item[0] = nxt
        else:
            nxt = item[0]
    total = sum(n for _, n in seq)
    T = int(np.ceil(total / sr / hop_s))
    P = np.zeros((T, NV), np.float32)
    pos = 0
    for vis, n in seq:
        a = int(pos / sr / hop_s)
        b = max(a + 1, int((pos + n) / sr / hop_s))
        P[a:min(b, T), V[vis]] = 1.0
        pos += n
    P[P.sum(axis=1) == 0, V["sil"]] = 1.0
    if edge_frames:
        k = np.ones(2 * edge_frames + 1, np.float32) / (2 * edge_frames + 1)
        P = np.stack([np.convolve(P[:, j], k, mode="same") for j in range(NV)], axis=1)
        P /= P.sum(axis=1, keepdims=True)
    return P
