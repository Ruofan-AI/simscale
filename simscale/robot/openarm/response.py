"""Frozen simulation response with explicit model identity and reset boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .feedback import BoundedFeedback, FeedbackConfig
from .residual import Residual


def quantize(value, lower, upper, bits):
    """Reproduce the reference controller's floor-based wire quantization."""
    levels = 2**bits - 1
    return (
        np.floor((np.clip(value, lower, upper) - lower) / (upper - lower) * levels) / levels * (upper - lower)
        + lower
    )


CONTROLLER_DIR = Path(__file__).resolve().parent / "calibrated"


def controller_files():
    """Verify every frozen parameter and URDF before constructing a controller."""
    directory = CONTROLLER_DIR
    lock = json.loads((directory / "lock.json").read_text())
    for name, record in lock["files"].items():
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Calibrated controller input changed: {name}")
    return directory


class Response:
    """One arm's stateful motor response, driven by simulation time only.

    The gravity callable permits an independent reference trace without Isaac.
    Production construction uses the pinned URDF through :meth:`from_assets`.
    Motor demand is saturated before adding the external plant residual, as in
    the frozen experiment. A second motor clamp would change that experiment.
    """

    period = 0.025

    def __init__(self, setup, residual, profile, side, gravity, *, feedback=True, response=True):
        if side not in ("left", "right"):
            raise ValueError("Expected left or right arm")
        self.side = side
        self.feedback_enabled = feedback
        self.response_enabled = response
        self.gravity = gravity
        self.residual_config = residual
        self.feedback_config = FeedbackConfig(**setup["feedback"][side])
        self.tmax = np.array([joint["tmax_nm"] for joint in profile["joints"]], float)
        self.vmax = np.array([joint["vmax_rad_s"] for joint in profile["joints"]], float)
        self.vmax[2:4] = 10.0  # Frozen interactive response overrides the passive profile.
        self.kp = quantize(np.array(setup["kp"], float), 0.0, 500.0, 12)
        self.kd = quantize(np.array(setup["kd"], float), 0.0, 5.0, 12)
        self.reset()

    @classmethod
    def from_assets(cls, side):
        import pinocchio as pin

        directory = controller_files()
        setup = json.loads((directory / "configuration.json").read_text())
        residual = json.loads((directory / f"{side}.json").read_text())
        profile = json.loads((directory / "motor_profile.json").read_text())
        urdf = directory / f"{side}.urdf"
        identity = hashlib.sha256(urdf.read_bytes()).hexdigest()
        if identity != setup["models"][side]["sha256"] or identity != residual["model_sha256"]:
            raise ValueError("Controller, payload and fitted model identities differ")
        full = pin.buildModelFromUrdf(str(urdf))
        fingers = [
            full.getJointId(name)
            for index in (1, 2)
            if full.existJointName(name := f"openarm_{side}_finger_joint{index}")
        ]
        model = pin.buildReducedModel(full, fingers, pin.neutral(full)) if fingers else full
        if model.nq != 7:
            raise ValueError("Expected seven arm joints with gripper inertia retained")
        data = model.createData()

        def gravity(position):
            return pin.computeGeneralizedGravity(model, data, position).copy()

        return cls(setup, residual, profile, side, gravity)

    def reset(self):
        self.residual = Residual(self.residual_config)
        self.fb = BoundedFeedback(self.feedback_config)
        self.updates = 0
        self.previous = None
        self.previous_t = None
        self.last_t = None
        self.command = None
        self.velocity = np.zeros(7)
        self.feed = np.zeros(7)
        self.external = np.zeros(7)
        self.peak = np.zeros(7)
        self.saturated_steps = 0
        self.settling = False
        self.demand = np.zeros(7)
        self.motor = np.zeros(7)

    def advance(
        self, t, desired, measured, measured_velocity, *, desired_velocity=None, settling=None, release=False
    ):
        desired = np.asarray(desired, float)
        measured = np.asarray(measured, float)
        measured_velocity = np.asarray(measured_velocity, float)
        if any(
            value.shape != (7,) or not np.isfinite(value).all()
            for value in (desired, measured, measured_velocity)
        ):
            raise ValueError("Expected seven finite joint values")
        if not np.isfinite(t) or t < 0 or (self.last_t is not None and t <= self.last_t):
            raise ValueError("Simulation time must increase; reset before replay")
        if t > self.updates * self.period + 1e-8:
            raise ValueError("Skipped a 40 Hz controller boundary")
        if desired_velocity is not None:
            desired_velocity = np.asarray(desired_velocity, float)
            if desired_velocity.shape != (7,) or not np.isfinite(desired_velocity).all():
                raise ValueError("Expected seven finite desired velocities")
        self.last_t = t
        if t + 1e-9 >= self.updates * self.period:
            velocity = (
                np.zeros(7) if self.previous is None else (desired - self.previous) / (t - self.previous_t)
            )
            if desired_velocity is not None:
                velocity = desired_velocity
            self.settling = bool(np.max(abs(velocity)) < 1e-5) if settling is None else bool(settling)
            self.command = quantize(desired, -12.5, 12.5, 16)
            self.velocity = quantize(velocity, -self.vmax, self.vmax, 12)
            gravity = self.gravity(desired)
            correction = np.zeros(7)
            if self.feedback_enabled:
                sensed = quantize(measured, -12.5, 12.5, 16)
                correction = self.fb.update(
                    t,
                    self.command,
                    sensed,
                    settling=self.settling,
                    release=release,
                    lower=np.maximum(-self.fb.caps, -self.tmax + 2 * self.tmax / 4095 - gravity),
                    upper=np.minimum(self.fb.caps, self.tmax - 2 * self.tmax / 4095 - gravity),
                )
            self.peak = np.maximum(self.peak, abs(correction))
            self.feed = quantize(gravity + correction, -self.tmax, self.tmax, 12)
            self.external = self.residual.update(self.command) if self.response_enabled else np.zeros(7)
            self.previous = desired.copy()
            self.previous_t = t
            self.updates += 1
        self.demand = (
            self.kp * (self.command - measured) + self.kd * (self.velocity - measured_velocity) + self.feed
        )
        self.saturated_steps += int(np.any(abs(self.demand) > self.tmax))
        self.motor = np.clip(self.demand, -self.tmax, self.tmax)
        return self.motor + self.external
