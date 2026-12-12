"""Explicit calibrated OpenArm actuator, ported from romoya-issac-arena; import after Kit starts."""

from dataclasses import MISSING

import numpy as np
import torch
from isaaclab.actuators import ActuatorBase, ActuatorBaseCfg
from isaaclab.utils import configclass

from .response import Response
from .stream import EndpointStream, validate_timing

# Joint 1-2 motor damping per drive profile. "frozen" is the fitted controller.
# The VR profiles are simulation tuning outside the fitted wire gain range.
SHOULDER_DAMPING = {"frozen": 5.0, "vr-shoulder-kd30": 30.0, "vr-shoulder-kd80": 80.0}


class CalibratedActuator(ActuatorBase):
    """Independent controller state per arm and environment, reset with the scene."""

    def __init__(self, cfg, *args, stiffness=None, damping=None, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        for value in (stiffness, damping):
            if value is not None and bool(torch.any(torch.as_tensor(value) != 0)):
                raise ValueError("Calibrated arms require zero solver drive gains")
        validate_timing(cfg.physics_dt, cfg.control_dt)
        expected = [f"openarm_{cfg.side}_joint{index}" for index in range(1, 8)]
        if set(self.joint_names) != set(expected):
            raise ValueError("Calibrated actuator requires exactly one seven-joint arm")
        self._order = [self.joint_names.index(name) for name in expected]
        self._inverse = np.argsort(self._order)
        self.streams = [
            EndpointStream(Response.from_assets(cfg.side), cfg.home, physics_dt=cfg.physics_dt)
            for _ in range(self._num_envs)
        ]
        for stream in self.streams:
            if not (stream.response.kp[:2] == 300.0).all():
                raise ValueError("Shoulder drive profiles expect the fitted kp=300")
            stream.response.kd[:2] = SHOULDER_DAMPING[cfg.drive_profile]

    def reset(self, env_ids=None):
        indices = list(range(self._num_envs)) if env_ids is None else env_ids
        for index in indices:
            self.streams[int(index)].reset()
        self.computed_effort[indices] = 0.0
        self.applied_effort[indices] = 0.0

    def start_from(self, env_ids, joint_pos):
        """Restart streams at a reset event's pose; ``joint_pos`` uses this actuator's joint order."""
        positions = torch.as_tensor(joint_pos).detach().cpu().numpy()[:, self._order]
        for index, position in zip(env_ids, positions, strict=True):
            self.streams[int(index)].reset(position)

    def begin_command(self):
        """Called before each control step's physics steps: its first step takes the new endpoint."""
        for stream in self.streams:
            stream.align()

    def compute(self, control_action, joint_pos, joint_vel):
        def array(value):
            return getattr(value, "torch", value).detach().cpu().numpy()[:, self._order]

        if control_action.joint_positions is None:
            raise ValueError("Calibrated response requires position endpoints")
        endpoints, positions, velocities = map(array, (control_action.joint_positions, joint_pos, joint_vel))
        applied, computed = [], []
        for index, stream in enumerate(self.streams):
            applied.append(
                stream.advance(endpoints[index], positions[index], velocities[index])[self._inverse]
            )
            computed.append((stream.response.demand + stream.response.external)[self._inverse])
        self.computed_effort[:] = torch.as_tensor(np.asarray(computed), device=self._device)
        self.applied_effort[:] = torch.as_tensor(np.asarray(applied), device=self._device)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class CalibratedActuatorCfg(ActuatorBaseCfg):
    class_type: type = CalibratedActuator
    side: str = MISSING
    physics_dt: float = 0.001
    control_dt: float = 0.025
    drive_profile: str = "vr-shoulder-kd30"
    home: tuple = (0.0, 0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0)
    stiffness: float = 0.0
    damping: float = 0.0
