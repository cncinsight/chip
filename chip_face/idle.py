"""Procedural life: blinks, head drift, breathing, gaze saccades, micro-expressions.

Non-repetition: every process is either a renewal process with random
intervals (blinks, saccades, breaths) or an Ornstein-Uhlenbeck process summed
with sinusoids at mutually incommensurate periods (ratios of the golden mean),
so no exact period exists. All randomness comes from one seeded generator per
session, which makes runs reproducible for tests and still varied per session.
"""
from __future__ import annotations
import math
import numpy as np

PHI = (1 + 5 ** 0.5) / 2


class OU:
    """Ornstein-Uhlenbeck: mean-reverting random walk."""

    def __init__(self, rng, theta: float, sigma: float):
        self.rng, self.theta, self.sigma, self.x = rng, theta, sigma, 0.0

    def step(self, dt: float) -> float:
        self.x += -self.theta * self.x * dt + self.sigma * math.sqrt(dt) * self.rng.standard_normal()
        return self.x


class Blinker:
    """Blink renewal process. Intervals 2-6 s (truncated lognormal, mean ~3.6 s),
    15% double blinks, close 70 ms / hold 30 ms / open 160 ms, small L/R lag."""

    CLOSE, HOLD, OPEN = 0.07, 0.03, 0.16

    def __init__(self, rng):
        self.rng = rng
        self.next_t = float(rng.uniform(0.8, 2.5))
        self.start = -10.0
        self.lag = 0.0
        self.pending_double = False
        self.last_interval = None
        self.history: list[float] = []

    def _interval(self) -> float:
        while True:
            x = float(self.rng.lognormal(math.log(3.4), 0.33))
            if 2.0 <= x <= 6.0:
                return x

    def request(self, t: float) -> None:
        """Opportunistic blink (gaze shift, phrase end). Respects a 1.2 s refractory gap."""
        if t - self.start > 1.2 and self.next_t - t > 0.4:
            self.next_t = t

    def _profile(self, u: float) -> float:
        if u < 0:
            return 0.0
        if u < self.CLOSE:
            x = u / self.CLOSE
            return x * x * (3 - 2 * x)
        u -= self.CLOSE
        if u < self.HOLD:
            return 1.0
        u -= self.HOLD
        if u < self.OPEN:
            x = 1 - u / self.OPEN
            return x * x * (3 - 2 * x)
        return 0.0

    def step(self, t: float) -> tuple[float, float]:
        if t >= self.next_t:
            self.history.append(t)
            self.start = t
            self.lag = float(self.rng.uniform(0, 0.012))
            if self.pending_double:
                self.pending_double = False
                self.next_t = t + self._interval()
            elif self.rng.random() < 0.15:
                self.pending_double = True
                self.next_t = t + 0.32
            else:
                self.next_t = t + self._interval()
        u = t - self.start
        return self._profile(u), self._profile(u - self.lag)


class Gaze:
    """Fixation/saccade process toward state-dependent targets.
    Saccade duration follows the main sequence (~21 ms + 2.2 ms/deg)."""

    def __init__(self, rng):
        self.rng = rng
        self.pos = np.zeros(2)
        self.src = np.zeros(2)
        self.dst = np.zeros(2)
        self.sac_t0 = -1.0
        self.sac_dur = 0.0
        self.next_t = 1.0
        self.drift = (OU(rng, 2.0, 0.004), OU(rng, 2.0, 0.004))
        self.on_saccade = None

    def retarget(self, t: float, target: np.ndarray, *, now: bool = True) -> None:
        self.src = self.pos.copy()
        self.dst = np.asarray(target, float)
        amp_deg = float(np.linalg.norm(self.dst - self.src)) * 57.3
        self.sac_dur = 0.021 + 0.0022 * amp_deg
        self.sac_t0 = t
        if self.on_saccade and amp_deg > 4:
            self.on_saccade(t)

    def step(self, t: float, dt: float, policy: dict) -> np.ndarray:
        if t >= self.next_t:
            if self.rng.random() < policy["contact"]:
                tgt = self.rng.normal(0, 0.015, 2)              # on the viewer's eyes
            else:
                c = np.asarray(policy.get("avert", (0.0, 0.0)))
                tgt = c + self.rng.normal(0, policy.get("spread", 0.08), 2)
            self.retarget(t, tgt)
            self.next_t = t + float(self.rng.lognormal(math.log(policy["fixation"]), 0.45))
        if self.sac_t0 >= 0:
            u = (t - self.sac_t0) / max(self.sac_dur, 1e-3)
            if u >= 1:
                self.pos = self.dst.copy()
                self.sac_t0 = -1
            else:
                s = u * u * (3 - 2 * u)
                self.pos = self.src + (self.dst - self.src) * s
        return self.pos + np.array([self.drift[0].step(dt), self.drift[1].step(dt)])


class Breath:
    """Breathing with per-cycle jittered period (3.6-5.2 s); inhale is shorter than exhale."""

    def __init__(self, rng):
        self.rng = rng
        self.phase = 0.0
        self.period = 4.4

    def step(self, dt: float, speaking: bool) -> float:
        self.phase += dt / self.period
        if self.phase >= 1:
            self.phase -= 1
            self.period = float(self.rng.uniform(3.6, 5.2)) * (0.8 if speaking else 1.0)
        p = self.phase
        return math.sin(math.pi * p / 0.4) ** 2 if p < 0.4 else math.cos(math.pi * (p - 0.4) / 1.2) ** 2 * 0.9 * (1 - (p - 0.4) / 0.6)


class HeadDrift:
    """Slow head motion: OU (dominant) + sway oscillators at incommensurate periods
    (7 s * PHI^k) whose phases random-walk, so no period ever repeats exactly."""

    PHASE_DIFFUSION = 0.5  # rad / sqrt(s)

    def __init__(self, rng):
        self.rng = rng
        self.ou = [OU(rng, 0.35, 0.018) for _ in range(5)]
        self.periods = np.array([7.0 * PHI ** k for k in range(3)])
        self.phases = rng.uniform(0, 2 * math.pi, (5, 3))
        self.amps = np.array([0.012, 0.018, 0.008, 0.004, 0.003])

    def step(self, t: float, dt: float) -> np.ndarray:
        self.phases += 2 * math.pi * dt / self.periods + self.PHASE_DIFFUSION * math.sqrt(dt) * self.rng.standard_normal(self.phases.shape)
        sway = (np.sin(self.phases) / np.arange(1, 4)).sum(axis=1) / 1.83
        ou = np.array([o.step(dt) for o in self.ou]) / 0.0215  # unit-variance OU
        return self.amps * (0.3 * sway + 0.8 * ou)  # pitch, yaw, roll, tx, ty


class MicroExpression:
    def __init__(self, rng):
        self.smile = OU(rng, 0.25, 0.02)
        self.brow = OU(rng, 0.3, 0.02)

    def step(self, dt: float) -> tuple[float, float]:
        return self.smile.step(dt), self.brow.step(dt)
