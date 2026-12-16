"""Local torque-response hypothesis; no robot interface or angle overrides."""

import numpy as np


def coordinate(q, anchor, axis):
    axis = np.asarray(axis)
    return float(np.clip(np.dot(np.asarray(q) - anchor, axis) / np.dot(axis, axis), 0.0, 1.0))


class Residual:
    def __init__(self, config):
        self.cfg = config
        self.coefficients = np.asarray(config["coefficients_nm"], float)
        self.caps = np.asarray(config["caps_nm"], float)
        if (
            self.coefficients.shape != (7, 3)
            or self.caps.shape != (7,)
            or not np.isfinite(self.coefficients).all()
            or not np.isfinite(self.caps).all()
            or np.any(self.caps <= 0)
            or np.any(self.caps > 3)
        ):
            raise ValueError("Invalid bounded residual model")
        self.anchor = np.asarray(config["anchor_rad"])
        self.axis = np.asarray(config["posture_axis_rad"])
        if (
            self.anchor.shape != (7,)
            or self.axis.shape != (7,)
            or not np.isfinite([self.anchor, self.axis]).all()
            or np.dot(self.axis, self.axis) < 1e-8
        ):
            raise ValueError("Invalid posture basis")
        self.previous = None
        self.direction = np.zeros(7)
        self.peak = np.zeros(7)
        self.clipped = 0

    def update(self, target):
        q = np.asarray(target)
        if self.previous is not None:
            delta = q - self.previous
            self.direction = np.where(abs(delta) > 1e-8, np.sign(delta), self.direction)
        self.previous = q.copy()
        s = coordinate(q, self.anchor, self.axis)
        value = (
            self.coefficients[:, 0] + self.coefficients[:, 1] * s + self.coefficients[:, 2] * self.direction
        )
        self.clipped += int(np.any(abs(value) > self.caps))
        value = np.clip(value, -self.caps, self.caps)
        self.peak = np.maximum(self.peak, abs(value))
        return value
