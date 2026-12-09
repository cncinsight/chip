"""Phonetic feature front end (DSP, no learned weights, no licenses).

Runs at a 10 ms hop on 16 kHz audio (25 ms Hamming window). Per analysis frame:
  energy_db  log energy relative to the utterance's running peak
  voicing    normalized autocorrelation peak in the 60-400 Hz pitch range
  zcr        zero-crossing rate
  hf_ratio   energy above 4 kHz / total
  lf_ratio   energy below 500 Hz / total (nasal murmur, voice bar)
  centroid   spectral centroid, Hz
  f1, f2     first two formants from LPC roots (order 14), Hz; nan if unvoiced
  flux       positive spectral flux (onset / plosive burst detector)

Four 10 ms frames make one 40 ms video frame, so mouth shapes can be placed
with sub-frame timing (plosive release, bilabial closure).
"""
from __future__ import annotations
import numpy as np
from scipy.signal import resample_poly, lfilter

SR = 16000
HOP = 160          # 10 ms
WIN = 400          # 25 ms
NFFT = 512
LPC_ORDER = 14
FEATURE_NAMES = ("energy_db", "voicing", "zcr", "hf_ratio", "lf_ratio", "centroid", "f1", "f2", "flux")
_FREQS = np.fft.rfftfreq(NFFT, 1 / SR)
_HF = _FREQS >= 4000
_LF = _FREQS < 500
_WINDOW = np.hamming(WIN)


def to_16k(pcm: np.ndarray, sr: int) -> np.ndarray:
    pcm = np.asarray(pcm, np.float32)
    if pcm.dtype.kind == "i":
        pcm = pcm / 32768.0
    if sr == SR:
        return pcm
    g = np.gcd(sr, SR)
    return resample_poly(pcm, SR // g, sr // g).astype(np.float32)


def _lpc(frame: np.ndarray, order: int) -> np.ndarray | None:
    r = np.correlate(frame, frame, "full")[len(frame) - 1: len(frame) + order]
    if r[0] <= 1e-9:
        return None
    r[0] *= 1.0001  # white-noise correction
    a = np.zeros(order + 1)
    a[0] = 1.0
    err = r[0]
    for i in range(1, order + 1):  # Levinson-Durbin
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / err
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        err *= 1 - k * k
        if err <= 0:
            return None
    return a


def _formants(frame: np.ndarray) -> tuple[float, float]:
    x = lfilter([1, -0.63], [1], frame * _WINDOW)
    a = _lpc(x, LPC_ORDER)
    if a is None:
        return np.nan, np.nan
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0]
    freqs = np.angle(roots) * SR / (2 * np.pi)
    bws = -np.log(np.abs(roots) + 1e-12) * SR / np.pi
    keep = (freqs > 200) & (freqs < 4000) & (bws < 500)
    f = np.sort(freqs[keep])
    f1 = f[0] if len(f) > 0 else np.nan
    f2 = f[1] if len(f) > 1 else np.nan
    if f1 > 1100:  # first resonance too high to be F1 (likely F2 with merged F1)
        f1, f2 = np.nan, f1
    return float(f1), float(f2)


class FeatureStream:
    """Incremental analyzer for one utterance. Feed audio chunks; read features."""

    def __init__(self, sr: int):
        self.sr = sr
        self._buf = np.zeros(0, np.float32)
        self._rest_in = np.zeros(0, np.float32)
        self.feats: list[np.ndarray] = []
        self._prev_mag: np.ndarray | None = None
        self._peak_db = -30.0
        self.closed = False

    @property
    def n_frames(self) -> int:
        return len(self.feats)

    def push(self, pcm: np.ndarray) -> int:
        """Add audio (any sr, float or int16). Returns number of new frames."""
        x = np.asarray(pcm)
        if x.dtype.kind == "i":
            x = x.astype(np.float32) / 32768.0
        x = np.concatenate([self._rest_in, x.astype(np.float32)])
        if self.sr != SR:
            # resample in blocks that are whole multiples of the ratio to stay seamless
            g = np.gcd(self.sr, SR)
            block = self.sr // g
            n = (len(x) // block) * block
            self._rest_in = x[n:]
            x = to_16k(x[:n], self.sr) if n else np.zeros(0, np.float32)
        else:
            self._rest_in = np.zeros(0, np.float32)
        self._buf = np.concatenate([self._buf, x])
        return self._analyze()

    def close(self) -> int:
        """End of utterance: flush with zero padding so the tail gets analyzed."""
        if self.closed:
            return 0
        n = self.push(np.zeros(int(self.sr * 0.03), np.float32))
        self.closed = True
        return n

    def _analyze(self) -> int:
        new = 0
        while True:
            start = len(self.feats) * HOP - WIN // 2
            end = start + WIN
            if end > len(self._buf):
                break
            if start < 0:
                fr = np.concatenate([np.zeros(-start, np.float32), self._buf[:end]])
            else:
                fr = self._buf[start:end]
            self.feats.append(self._frame_features(fr))
            new += 1
        return new

    def _frame_features(self, fr: np.ndarray) -> np.ndarray:
        e = float(np.mean(fr * fr)) + 1e-10
        edb = 10 * np.log10(e)
        self._peak_db = max(self._peak_db - 0.02, edb)  # slow-decaying peak
        rel = edb - self._peak_db
        spec = np.abs(np.fft.rfft(fr * _WINDOW, NFFT)) ** 2
        tot = spec.sum() + 1e-12
        hf = spec[_HF].sum() / tot
        lf = spec[_LF].sum() / tot
        cen = float((spec * _FREQS).sum() / tot)
        zcr = float(np.mean(np.abs(np.diff(np.signbit(fr).astype(np.int8)))))
        # voicing: normalized autocorrelation in pitch range
        frc = fr - fr.mean()
        ac = np.correlate(frc, frc, "full")[WIN - 1:]
        lo, hi = SR // 400, SR // 60
        # energy-normalized autocorrelation (unbiased for lag): 1.0 = perfectly periodic
        c = np.cumsum(frc * frc)
        tot_e = c[-1]
        lags = np.arange(lo, hi)
        e_head = c[WIN - 1 - lags]                 # sum x[:N-k]^2
        e_tail = tot_e - c[lags - 1]               # sum x[k:]^2
        nac = ac[lo:hi] / (np.sqrt(e_head * e_tail) + 1e-9)
        voicing = float(nac.max()) if tot_e > 1e-8 else 0.0
        mag = np.log1p(spec * 1e4)
        flux = 0.0 if self._prev_mag is None else float(np.maximum(mag - self._prev_mag, 0).mean())
        self._prev_mag = mag
        if voicing > 0.35 and rel > -35:
            f1, f2 = _formants(fr)
        else:
            f1, f2 = np.nan, np.nan
        return np.array([rel, voicing, zcr, hf, lf, cen, f1, f2, flux], np.float32)

    def matrix(self) -> np.ndarray:
        return np.stack(self.feats) if self.feats else np.zeros((0, len(FEATURE_NAMES)), np.float32)
