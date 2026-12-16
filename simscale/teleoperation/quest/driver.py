"""Cartesian controller targets turned into absolute joint-position actions; import after Kit starts.

Ported from romoya-issac-arena's ``JointPositionTeleop`` (``teleop/control.py``) onto
simscale's robot table: each controller side drives the manipulator with that ``side``,
and the action follows ``env.robot.layout``. The control law is arena's: damped
least-squares IK on the PhysX Jacobian, a rate-limited moving reference, and an integrated
joint correction that removes the steady pose error of the compliant calibrated arm.

Three changes from arena. The first two are bounds the IK step holds a joint at while the
other joints serve the pose (arena only clamps the IK result to the USD limits):

* Joint targets stay ``LIMIT_MARGIN_RAD`` inside the USD limits. A calibrated joint that
  reaches its hard stop locks there: PhysX reports the limit's recovery velocity (2-5 rad/s
  at a still joint), the motor's damping term pushes harder into the stop, and the
  saturated joint no longer follows commands away from it.
* A manipulator's ``ik_keep_out`` bands (robot YAML, ``{joint: [low, high]}``) are kept out
  of from the side the joint is on. OpenArm's are kinematic singularities of the IK (see
  ``configs/robot/openarm.yaml``).

The third: position comes before rotation (``limited_dls_step``). With joints held, a single
6D DLS gives up position for rotation and the gripper drifts away from the operator's hand.

Damped differential IK is not an obstacle-aware planner. The scene's collision model
remains responsible for contact.
"""

from dataclasses import dataclass
from math import isfinite

import torch
import warp as wp
from isaaclab.utils.math import apply_delta_pose, compute_pose_error

from .clutch import ArmClutch, Pose

LIMIT_MARGIN_RAD = 0.1  # joint targets stay this far inside the USD joint limits
DLS_DAMPING = 0.05  # arena's DifferentialIKController lambda_val, for each task


def _torch(value):
    if isinstance(value, wp.array):
        return wp.to_torch(value)
    return getattr(value, "torch", value)


def _dls(jacobian, rhs, damping):
    """Damped least squares ``J^T (J J^T + damping^2 I)^-1 rhs``; ``rhs`` (N, rows, k) -> (N, joints, k)."""
    eye = damping**2 * torch.eye(jacobian.shape[1], dtype=jacobian.dtype, device=jacobian.device)
    return jacobian.mT @ torch.linalg.solve(jacobian @ jacobian.mT + eye, rhs)


def limited_dls_step(jacobian, error, reference, lower, upper, damping=DLS_DAMPING):
    """Joint step toward a 6D pose ``error`` (position m, rotation rad): position first, rotation
    with the joint motion left over, and joints held at their bounds.

    Both tasks are damped least squares. A joint whose commanded ``reference`` sits on (or past)
    ``lower``/``upper`` and whose step points further out is held, and the step is solved again
    with the remaining joints. When the arm can reach the pose this converges like arena's
    single DLS; when held joints leave too few for both, the hand stays where the operator's
    hand is and the rotation lags, instead of the TCP drifting away to fix the rotation.
    Shapes: ``jacobian`` (N, 6, J), ``error`` (N, 6), ``reference``/``lower``/``upper`` (N, J).
    """
    free = torch.ones_like(reference, dtype=torch.bool)
    identity = torch.eye(reference.shape[-1], dtype=jacobian.dtype, device=jacobian.device)
    while True:
        masked = jacobian * free[:, None, :]
        position, rotation = masked[:, :3], masked[:, 3:]
        first = _dls(position, error[:, :3, None], damping)
        null = identity - torch.linalg.pinv(position) @ position  # projector onto the position null space
        second = _dls(rotation @ null, error[:, 3:, None] - rotation @ first, damping)
        step = (first + null @ second)[..., 0] * free
        blocked = free & (((reference >= upper) & (step > 0)) | ((reference <= lower) & (step < 0)))
        if not blocked.any():
            return step
        free &= ~blocked


@dataclass
class _ArmControl:
    """One manipulator's controller state."""

    arm: object  # simscale.robot.robot.Arm
    arm_slice: slice
    gripper_column: int
    clutch: ArmClutch
    keep_out: tuple  # ((arm joint index, low, high), ...)
    holding: bool = True
    hold_pose: Pose | None = None
    command_position: torch.Tensor | None = None
    command_quaternion: torch.Tensor | None = None
    command_q: torch.Tensor | None = None

    def link_pose(self):
        """Measured end-effector position (1, 3) and XYZW quaternion (1, 4)."""
        pose = self.arm.eef_pose_w()
        return pose[:, :3], pose[:, 3:7]

    def pose(self):
        position, quaternion = self.link_pose()
        return Pose(tuple(position[0].tolist()), tuple(quaternion[0].tolist()))


class JointPositionTeleop:
    """Writes absolute joint targets for both arms into :attr:`actions`, shape ``(1, layout.dim)``."""

    def __init__(
        self,
        env,
        *,
        gain=1.0,
        joint_speed_rad_s=1.0,
        translation_speed_m_s=0.25,
        rotation_speed_rad_s=1.5,
        max_lead_rad=0.1,
    ):
        if env.num_envs != 1:
            raise ValueError("Human demonstration collection requires exactly one environment")
        limits = (joint_speed_rad_s, translation_speed_m_s, rotation_speed_rad_s)
        if not all(isfinite(v) and v > 0 for v in limits):
            raise ValueError("Motion limits must be finite and positive")
        self.joint_speed, self.translation_speed, self.rotation_speed = limits
        self.max_lead = max_lead_rad
        self.dt = env.step_dt
        layout = env.robot.layout
        self.actions = torch.zeros((1, layout.dim), device=env.device)
        self.arms = {}
        for name in layout.names:
            arm = env.robot.arm(name)
            side = arm.manipulator.side
            if not arm.asset.is_fixed_base:
                raise ValueError("This joint-position teleop driver supports fixed-base robots")
            if side in self.arms:
                raise ValueError(f"Two manipulators claim the {side} controller")
            self.arms[side] = _ArmControl(
                arm=arm,
                arm_slice=layout.arm_slice(name),
                gripper_column=layout.gripper_index(name),
                clutch=ArmClutch(gain=gain, orientation_mode="relative"),
                keep_out=tuple(
                    (arm.manipulator.arm_joints.index(joint), float(low), float(high))
                    for joint, (low, high) in env.robot.spec.raw["manipulators"][name].get("ik_keep_out", {}).items()
                ),
            )
        if set(self.arms) != {"left", "right"}:
            raise ValueError(f"Quest teleop needs a left and a right manipulator, got {sorted(self.arms)}")
        self.reset()

    def _write_joint_target(self, control, target):
        control.command_q = target.clone()
        self.actions[:, control.arm_slice] = target

    def reset(self):
        """Hold every arm where it is; each clutch then needs a release before a squeeze."""
        for control in self.arms.values():
            control.clutch.reset()
            control.holding = True
            control.hold_pose = control.pose()
            position, quaternion = control.link_pose()
            control.command_position, control.command_quaternion = position.clone(), quaternion.clone()
            self._write_joint_target(control, control.arm.arm_joint_pos())
            self.actions[:, control.gripper_column] = control.arm.gripper.open

    def update(self, samples, *, active):
        """Map ``{side: ControllerSample}`` to joint targets. Inactive arms hold their measured pose."""
        for side, control in self.arms.items():
            actual = control.pose()
            target = control.clutch.update(samples[side], actual, active=active)
            arm = control.arm
            current = arm.arm_joint_pos()
            gripper = arm.gripper
            self.actions[:, control.gripper_column] = gripper.closed if target.gripper_closed else gripper.open
            position, quaternion = control.link_pose()
            if target.pose is None and (not control.holding or not active):
                control.hold_pose = actual
                control.command_position, control.command_quaternion = position.clone(), quaternion.clone()
            pose = target.pose or control.hold_pose
            if not active:
                control.holding = True
                continue
            if control.holding and target.pose is not None:
                control.command_position, control.command_quaternion = position.clone(), quaternion.clone()
            control.holding = target.pose is None
            desired_pos = self.actions.new_tensor(pose.position_m)[None]
            desired_quat = self.actions.new_tensor(pose.orientation_xyzw)[None]
            # Limit the moving reference, not the feedback error. Capping the error
            # relative to the measured pose keeps the outer loop from building enough
            # correction against gravity and leaves a persistent drift.
            dp, dr = compute_pose_error(control.command_position, control.command_quaternion, desired_pos, desired_quat)
            dp *= torch.clamp(self.translation_speed * self.dt / dp.norm(dim=-1, keepdim=True).clamp_min(1e-8), max=1.0)
            dr *= torch.clamp(self.rotation_speed * self.dt / dr.norm(dim=-1, keepdim=True).clamp_min(1e-8), max=1.0)
            command_pos, command_quat = apply_delta_pose(
                control.command_position, control.command_quaternion, torch.cat((dp, dr), dim=-1)
            )
            control.command_position, control.command_quaternion = command_pos, command_quat
            # A fixed base has no root body row in the PhysX Jacobian.
            jacobian = _torch(arm.asset.root_view.get_jacobians())[:, arm.eef_body_id - 1][..., arm.arm_joint_ids]
            limits = _torch(arm.asset.data.soft_joint_pos_limits)[:, arm.arm_joint_ids]
            lower, upper = limits[..., 0] + LIMIT_MARGIN_RAD, limits[..., 1] - LIMIT_MARGIN_RAD
            for index, low, high in control.keep_out:
                if current[0, index] < 0.5 * (low + high):
                    upper[:, index] = upper[:, index].clamp(max=low)
                else:
                    lower[:, index] = lower[:, index].clamp(min=high)
            error = torch.cat(compute_pose_error(position, quaternion, command_pos, command_quat), dim=-1)
            solved = current + limited_dls_step(jacobian, error, control.command_q, lower, upper)
            # Integrate a damped correction into the commanded joint reference. This removes
            # the steady pose error of the compliant joints under gravity. Bounding the
            # reference lead prevents windup against contact.
            target_q = control.command_q + 0.2 * (solved - current)
            target_q = torch.maximum(current - self.max_lead, torch.minimum(current + self.max_lead, target_q))
            step = self.joint_speed * self.dt
            target_q = control.command_q + torch.clamp(target_q - control.command_q, min=-step, max=step)
            target_q = torch.maximum(lower, torch.minimum(upper, target_q))
            if not torch.isfinite(target_q).all():
                raise RuntimeError(f"Nonfinite {side} IK output; teleoperation stopped")
            self._write_joint_target(control, target_q)
