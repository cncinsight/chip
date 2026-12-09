"""Viseme inference + coarticulation.

1. VisemeClassifier: phonetic features -> soft viseme posteriors (15-class set,
   same inventory as the common MPEG-4 / Oculus viseme sets).
   Default is a knowledge-based model (acoustic phonetics: formant space for
   vowels, frication spectra, burst spectra, nasal murmur). A neural phoneme
   posterior model can replace it behind the same interface (see
   NeuralPhonemePosteriors in docs/DESIGN.md).

2. Coarticulator: generalization of the Cohen-Massaro (1993) dominance model to
   soft posteriors. Each viseme v pulls each articulator j toward target T[v,j]
   with a dominance function D_vj(dt) = a_vj * exp(-theta_v(dt) * |dt|), with
   separate anticipatory (future) and carry-over (past) rates. The articulator
   value is the dominance-weighted mean of targets over a +-200 ms window:

      x_j(t) = sum_tau sum_v P[tau,v] D_vj(t-tau) T[v,j]
               ---------------------------------------
               sum_tau sum_v P[tau,v] D_vj(t-tau)

   High-dominance visemes (p/b/m closure, f/v tuck, oo rounding) hit their
   targets; low-dominance ones (schwa-like, t/d/k) take their shape from
   neighbours, which is what real speech looks like.
"""
from __future__ import annotations
import numpy as np
from .audio_features import FEATURE_NAMES

VISEMES = ("sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR", "aa", "E", "ih", "oh", "ou")
V = {n: i for i, n in enumerate(VISEMES)}
NV = len(VISEMES)
F = {n: i for i, n in enumerate(FEATURE_NAMES)}

# articulator targets: jaw_open lip_close lip_round lip_spread upper_lip_raise lower_lip_tuck teeth_show tongue_show
TARGETS = np.array([
    [0.00, 0.35, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # sil: relaxed closed
    [0.00, 1.00, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00],  # PP  p b m
    [0.12, 0.00, 0.00, 0.10, 0.35, 1.00, 0.70, 0.00],  # FF  f v
    [0.22, 0.00, 0.00, 0.15, 0.10, 0.00, 0.60, 1.00],  # TH
    [0.25, 0.00, 0.00, 0.20, 0.05, 0.00, 0.55, 0.30],  # DD  t d
    [0.30, 0.00, 0.00, 0.10, 0.00, 0.00, 0.40, 0.00],  # kk  k g
    [0.20, 0.00, 0.75, 0.00, 0.20, 0.00, 0.60, 0.00],  # CH  ch j sh
    [0.12, 0.00, 0.00, 0.55, 0.10, 0.00, 0.85, 0.00],  # SS  s z
    [0.18, 0.00, 0.00, 0.15, 0.00, 0.00, 0.35, 0.40],  # nn  n l
    [0.25, 0.00, 0.55, 0.00, 0.05, 0.00, 0.25, 0.00],  # RR  r
    [0.85, 0.00, 0.00, 0.10, 0.10, 0.00, 0.40, 0.10],  # aa
    [0.50, 0.00, 0.00, 0.45, 0.10, 0.00, 0.55, 0.05],  # E
    [0.28, 0.00, 0.00, 0.70, 0.05, 0.00, 0.60, 0.00],  # ih  ee
    [0.55, 0.00, 0.65, 0.00, 0.00, 0.00, 0.10, 0.00],  # oh
    [0.25, 0.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # ou  oo w
], np.float32)

# dominance magnitude per viseme x articulator (how strongly it insists)
DOM = np.ones((NV, 8), np.float32)
DOM[V["sil"]] = 0.6
DOM[V["PP"], 1] = 6.0          # bilabial seal must happen
DOM[V["PP"], 0] = 3.0          # ... which needs the jaw raised
DOM[V["FF"], 5] = 5.0          # lip tuck must happen
DOM[V["FF"], 4] = 3.0
DOM[V["ou"], 2] = 3.5          # rounding spreads to neighbours
DOM[V["CH"], 2] = 2.5
DOM[V["oh"], 2] = 2.0
DOM[V["ih"], 3] = 2.0
DOM[V["SS"], 3] = 1.5
DOM[V["TH"], 7] = 4.0
for v in ("DD", "kk", "nn"):   # alveolars/velars: shape borrowed from context
    DOM[V[v], :4] = 0.35
for v in ("aa", "E", "oh"):
    DOM[V[v], 0] = 2.0         # open vowels own the jaw

# temporal rates (1/s): anticipation (future segments influence now) vs carry-over
THETA_ANT = np.full(NV, 22.0, np.float32)
THETA_CAR = np.full(NV, 30.0, np.float32)
THETA_ANT[V["ou"]] = 9.0       # lip rounding anticipated up to ~200 ms ("soon")
THETA_ANT[V["CH"]] = 12.0
THETA_ANT[V["PP"]] = 18.0
THETA_CAR[V["PP"]] = 45.0      # release is quick
THETA_ANT[V["sil"]] = 40.0     # silence should not pre-close the mouth early
THETA_CAR[V["sil"]] = 40.0

# male vowel prototypes in (F1, F2), Hz  (Peterson & Barney / Hillenbrand ranges)
VOWEL_PROTO = {
    "aa": (720, 1220), "E": (560, 1780), "ih": (330, 2150),
    "oh": (520, 920), "ou": (340, 900), "RR": (460, 1320),
}


def _sig(x, k=1.0):
    return 1.0 / (1.0 + np.exp(-k * x))


class VisemeClassifier:
    """Knowledge-based soft viseme posteriors from FeatureStream frames."""

    silence_db = -42.0

    def posteriors(self, feats: np.ndarray) -> np.ndarray:
        T = len(feats)
        P = np.zeros((T, NV), np.float32)
        if T == 0:
            return P
        e = feats[:, F["energy_db"]]
        vo = feats[:, F["voicing"]]
        zcr = feats[:, F["zcr"]]
        hf = feats[:, F["hf_ratio"]]
        lf = feats[:, F["lf_ratio"]]
        cen = feats[:, F["centroid"]]
        f1 = feats[:, F["f1"]]
        f2 = feats[:, F["f2"]]
        flux = feats[:, F["flux"]]

        speech = _sig(e - self.silence_db, 0.5)                    # 0 silence .. 1 speech
        # energy relative to the local maximum (+-150 ms): consonants are dips between vowels
        n = 15
        pad = np.pad(e, n, mode="edge")
        loc = e - np.lib.stride_tricks.sliding_window_view(pad, 2 * n + 1).max(axis=1)
        voiced = _sig((vo - 0.6) * 14)
        fric = _sig((hf - 0.25) * 14) * _sig((zcr - 0.18) * 20)
        sonorant = voiced * (1 - fric)
        # nasal murmur: voiced, low-frequency dominated, clearly weaker than nearby vowels
        nasal = sonorant * _sig((lf - 0.88) * 30) * _sig((-loc - 5) * 0.8)
        # weak closure/obstruent: well below local peak, not fricative-noisy
        dip = speech * (1 - nasal) * (1 - fric) * _sig((-loc - 12) * 0.5)
        sonorant = sonorant * (1 - dip)

        P[:, V["sil"]] = 1 - speech
        # vowels / approximants in formant space (log-frequency Gaussian)
        vowel_mass = speech * sonorant * (1 - nasal)
        have = np.isfinite(f1) & np.isfinite(f2)
        lf1 = np.log(np.where(have, f1, 500))
        lf2 = np.log(np.where(have, f2, 1500))
        L = np.zeros((T, len(VOWEL_PROTO)), np.float32)
        for k, (pf1, pf2) in enumerate(VOWEL_PROTO.values()):
            L[:, k] = -((lf1 - np.log(pf1)) ** 2 / (2 * 0.18 ** 2) + (lf2 - np.log(pf2)) ** 2 / (2 * 0.16 ** 2))
        L -= L.max(axis=1, keepdims=True)
        W = np.exp(L)
        W /= W.sum(axis=1, keepdims=True)
        W[~have] = np.array([0.25, 0.35, 0.15, 0.1, 0.05, 0.1])     # schwa-ish prior when formants missing
        for k, name in enumerate(VOWEL_PROTO):
            P[:, V[name]] += vowel_mass * W[:, k]
        # nasals: m vs n is not reliably audible -> split, closure leans to PP
        P[:, V["nn"]] += speech * nasal * 0.55
        P[:, V["PP"]] += speech * nasal * 0.45
        # fricatives by spectral centroid
        fm = speech * fric
        s_like = _sig((cen - 4800) / 300)
        sh_like = _sig((cen - 2800) / 300) * (1 - s_like)
        weak = _sig((-e - 18) * 0.5)  # f / th are quiet and flat
        P[:, V["SS"]] += fm * s_like * (1 - weak * 0.6)
        P[:, V["CH"]] += fm * sh_like
        rest = fm * (1 - s_like * (1 - weak * 0.6) - sh_like).clip(0)
        P[:, V["FF"]] += rest * 0.65
        P[:, V["TH"]] += rest * 0.35
        # weak closures (stop gaps, voice bars): place is unknown from the gap alone; give it a
        # prior over stop places, then _label_stops sharpens it with the burst that follows
        P[:, V["PP"]] += dip * 0.25
        P[:, V["DD"]] += dip * 0.4
        P[:, V["kk"]] += dip * 0.35
        # residual: voiced-but-noisy / weak transitional frames -> neutral alveolar
        resid = (speech - P[:, 1:].sum(axis=1)).clip(0)
        P[:, V["DD"]] += resid * 0.5
        P[:, V["E"]] += resid * 0.5
        # plosives: an onset burst after a closure. Label the closure gap with the
        # burst's place of articulation (needs lookahead: the closure precedes the burst).
        self._label_stops(P, e, flux, cen)
        P /= P.sum(axis=1, keepdims=True) + 1e-9
        return P

    def _label_stops(self, P, e, flux, cen):
        T = len(e)
        if T < 4:
            return
        thr = max(0.6, float(np.percentile(flux, 92)))
        for t in range(2, T):
            if flux[t] < thr or e[t] - e[t - 2] < 9:
                continue
            # find the closure (low-energy run) just before the burst, <= 150 ms
            k = t - 1
            while k > 0 and t - k < 15 and e[k] < e[t] - 12:
                k -= 1
            gap = t - 1 - k
            if gap < 2:
                continue
            c = float(cen[t])
            if c < 1800:
                place = "PP"   # diffuse-falling burst: bilabial
            elif c < 3400:
                place = "kk"   # compact mid-frequency burst: velar
            else:
                place = "DD"   # diffuse-rising: alveolar
            sl = slice(k + 1, t + 1)
            P[sl] *= 0.2
            P[sl, V[place]] += 0.8


class Coarticulator:
    """Dominance-weighted blending of viseme targets over time (10 ms grid)."""

    def __init__(self, hop_s: float = 0.01, half_window_s: float = 0.2, sharpen: float = 2.0):
        self.hop = hop_s
        # posteriors are sharpened before blending so that a small, uncertain PP mass
        # cannot borrow the closure's high dominance (that would close the lips on vowels)
        self.sharpen = sharpen
        n = int(round(half_window_s / hop_s))
        dt = np.arange(-n, n + 1) * hop_s       # dt = tau - t (positive = future)
        self.n = n
        th = np.where(dt[None, :] > 0, THETA_ANT[:, None], THETA_CAR[:, None])
        self.kern = np.exp(-th * np.abs(dt)[None, :]).astype(np.float32)  # [NV, 2n+1]

    def articulate(self, P: np.ndarray, t_idx: float) -> np.ndarray:
        """Articulator vector (8,) at fractional analysis index t_idx.
        Frames beyond the end of P are treated as silence only if the utterance is
        closed; the caller pads with the last posterior otherwise (causal degrade)."""
        T = len(P)
        if T == 0:
            return TARGETS[V["sil"]].copy()
        c = int(round(t_idx))
        lo, hi = c - self.n, c + self.n + 1
        idx = np.clip(np.arange(lo, hi), 0, T - 1)
        Pw = P[idx]                                          # [W, NV]
        out_of = (np.arange(lo, hi) < 0) | (np.arange(lo, hi) >= T)
        if out_of.any():
            Pw = Pw.copy()
            Pw[out_of] = 0
            Pw[out_of, V["sil"]] = 1.0
        if self.sharpen != 1.0:
            Pw = Pw ** self.sharpen
            Pw = Pw / (Pw.sum(axis=1, keepdims=True) + 1e-9)
        w = Pw.T * self.kern                                 # [NV, W]
        wv = w.sum(axis=1)                                   # [NV]
        num = (wv[:, None] * DOM * TARGETS).sum(axis=0)
        den = (wv[:, None] * DOM).sum(axis=0) + 1e-9
        return (num / den).astype(np.float32)
