"""Map 40 Hz endpoints to the frozen or reduced-rate motor-response timeline."""

import math

import numpy as np


def validate_timing(physics_dt, control_dt):
    """Return steps per command for the frozen timing or the 240 Hz VR variant.

    Both retain the fitted 40 Hz feedback and one-command endpoint delay. The
    reduced-rate plant has not inherited the frozen 1 kHz plant qualification.
    """
    supported = (0.001, 1 / 240)
    if not math.isclose(control_dt, 0.025, rel_tol=0, abs_tol=1e-12) or not any(
        math.isclose(physics_dt, value, rel_tol=0, abs_tol=1e-12) for value in supported
    ):
        raise ValueError("Calibrated controller requires 40 Hz actions and either 1000 Hz or 240 Hz physics")
    return round(control_dt / physics_dt)


class EndpointStream:
    """Keep the reference's previous-endpoint position and current-segment velocity.

    At a command boundary the reference interpolator is at the preceding endpoint,
    not the new endpoint. Hold it for 25 ms: 25 steps at 1 kHz or six at 240 Hz.
    Omitting this delay changes the original experiment's controller.
    """

    def __init__(self, response, home, *, physics_dt=0.001):
        self.decimation = validate_timing(physics_dt, response.period)
        self.physics_dt = physics_dt
        self.response = response
        self.home = np.asarray(home, float).copy()
        if self.home.shape != (7,) or not np.isfinite(self.home).all():
            raise ValueError("Expected seven finite home joint positions")
        self.reset()

    def reset(self, start=None):
        """Restart at ``home``, or at ``start`` when a reset event wrote another pose.

        The first boundary holds the previous endpoint. If that is not the pose
        the joints start in, the motor pulls toward it with a feedforward spike.
        """
        start = self.home if start is None else np.asarray(start, float)
        if start.shape != (7,) or not np.isfinite(start).all():
            raise ValueError("Expected seven finite start joint positions")
        self.response.reset()
        self.tick = 0
        self.previous_endpoint = start.copy()
        self.target = start.copy()
        self.velocity = np.zeros(7)

    def align(self):
        """Make the next physics step a command boundary, unless it already is.

        ``env.reset`` writes the actuators once more after restarting them, outside any
        control step. Without this, that extra tick moves every later boundary to the last
        physics step of its control step: each command would act 24 ms late.
        """
        self.tick = -(-self.tick // self.decimation) * self.decimation

    def advance(self, endpoint, measured, measured_velocity, *, commands_only=False):
        boundary = self.tick % self.decimation == 0
        if boundary:
            endpoint = np.asarray(endpoint, float)
            if endpoint.shape != (7,) or not np.isfinite(endpoint).all():
                raise ValueError("Expected seven finite endpoint joint positions")
            self.target = self.previous_endpoint.copy()
            self.velocity = (endpoint - self.previous_endpoint) / self.response.period
            self.previous_endpoint = endpoint.copy()
        # An implicit solver integrates the held motor law itself. It needs
        # fresh feedback/feedforward only at the unchanged 40 Hz boundaries.
        effort = None
        if boundary or not commands_only:
            effort = self.response.advance(
                self.tick * self.physics_dt,
                self.target,
                measured,
                measured_velocity,
                desired_velocity=self.velocity,
            )
        self.tick += 1
        return effort
