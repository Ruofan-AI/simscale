"""Bilateral bounded settling correction. Pure numeric code; no motor interface.

This candidate is not a general controller default or physical qualification.
The host must supply fresh feedback, actual timing and an explicit motion phase.
"""

from dataclasses import dataclass
import numpy as np

POSITION_INCREMENT = 25 / 65535


@dataclass(frozen=True)
class FeedbackConfig:
    caps: tuple
    rates: tuple
    ki: tuple
    release_rate: float = 0.4
    prediction_s: float = 0.4
    deadband_counts: float = 1.5
    moving_threshold: float = np.deg2rad(0.04)
    delay_s: float = 0.5
    accumulation_s: float = 8.0

    @classmethod
    def for_side(cls, side):
        if side == "right":
            return cls(
                (1.5, 0.75, 0.9, 1.5, 0.35, 0.6, 0.35),
                (0.4, 0.3, 0.2, 0.4, 0.12, 0.2, 0.12),
                (120, 120, 120, 120, 32, 32, 32),
            )
        if side == "left":
            return cls(
                (1.2, 1.0, 0.8, 1.0, 0.35, 0.35, 0.35),
                (0.3, 0.25, 0.2, 0.3, 0.12, 0.12, 0.12),
                (96, 96, 96, 96, 12, 15.5, 12.5),
            )
        raise ValueError("Unknown arm")


class BoundedFeedback:
    def __init__(self, config):
        self.cfg = config
        self.caps = np.asarray(config.caps, float)
        self.rates = np.asarray(config.rates, float)
        self.ki = np.asarray(config.ki, float)
        if any(
            x.shape != (7,) or not np.isfinite(x).all() or np.any(x <= 0)
            for x in (self.caps, self.rates, self.ki)
        ):
            raise ValueError("Seven finite positive joint parameters required")
        self.value = np.zeros(7)
        self.velocity = np.zeros(7)
        self.last_t = None
        self.history = []
        self.settle_start = None
        self.last_target = None
        self.cap_ticks = 0
        self.timeout_ticks = 0

    def update(
        self, t, target, measured, *, settling, release=False, feedback_age_s=0.0, lower=None, upper=None
    ):
        qd, q = np.asarray(target, float), np.asarray(measured, float)
        if qd.shape != (7,) or q.shape != (7,) or not np.isfinite([qd, q]).all():
            raise ValueError("Invalid joint feedback or target")
        if not np.isfinite(t) or not 0 <= feedback_age_s <= 0.15:
            raise ValueError("Invalid time or stale feedback")
        dt = 0.0 if self.last_t is None else t - self.last_t
        if not 0 <= dt <= 0.05 + 1e-8:
            raise ValueError("Control interval outside candidate range")
        lo = -self.caps if lower is None else np.maximum(-self.caps, np.asarray(lower, float))
        hi = self.caps if upper is None else np.minimum(self.caps, np.asarray(upper, float))
        if lo.shape != (7,) or hi.shape != (7,) or not np.isfinite([lo, hi]).all() or np.any(lo > hi):
            raise ValueError("Invalid available torque bounds")
        if self.last_target is not None and np.max(abs(qd - self.last_target)) > POSITION_INCREMENT * 0.25:
            self.settle_start = None
        self.last_target = qd.copy()
        self.last_t = t
        self.history.append((t, q.copy()))
        while len(self.history) > 1 and self.history[1][0] <= t - 0.2:
            self.history.pop(0)
        span = t - self.history[0][0]
        self.velocity = (q - self.history[0][1]) / span if span > 0.1 else np.zeros(7)
        if release or not settling:
            self.settle_start = None
            self.value += np.clip(-self.value, -self.cfg.release_rate * dt, self.cfg.release_rate * dt)
        else:
            if self.settle_start is None:
                self.settle_start = t
            elapsed = t - self.settle_start
            e = qd - q
            predicted = e - self.cfg.prediction_s * self.velocity
            crossing = predicted * self.value < 0
            inside = abs(e) <= POSITION_INCREMENT * self.cfg.deadband_counts
            moving = (abs(self.velocity) > self.cfg.moving_threshold) & (self.velocity * e > 0)
            unwind = np.sign(self.value) * np.minimum(abs(self.value), self.cfg.release_rate * dt)
            self.value = np.where(crossing, self.value - unwind, self.value)
            active = (
                (~crossing)
                & (~inside)
                & (~moving)
                & (elapsed >= self.cfg.delay_s)
                & (elapsed < self.cfg.delay_s + self.cfg.accumulation_s)
            )
            self.value += np.where(active, np.clip(self.ki * e * dt, -self.rates * dt, self.rates * dt), 0.0)
            self.timeout_ticks += int(
                elapsed >= self.cfg.delay_s + self.cfg.accumulation_s and np.any(~inside)
            )
        bounded = np.clip(self.value, lo, hi)
        self.cap_ticks += int(np.any(abs(self.value - bounded) > 1e-12))
        # Store the achievable correction, not a hidden accumulating demand.
        self.value = bounded
        return self.value.copy()
