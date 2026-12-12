"""Shared MimicGen embodiment base for the bimanual robots.

The IsaacLab Mimic interface mixes two concerns: embodiment methods (eef pose <->
joint action, via FK/IK) and task methods (subtask signals, object poses). The
embodiment methods are identical for every task, so they live here once;
task envs subclass this and implement only the task methods
(``get_subtask_term_signals`` and ``get_object_poses``).

Mimic eef names are the robot's manipulator names (``"left_arm"``, ``"right_arm"``).
Every joint, body and action column is resolved by name through ``self.robot``.
"""

from collections.abc import Sequence
from typing import Protocol

import torch
import warp as wp

import isaaclab.utils.math as PoseUtils
from isaaclab.envs import ManagerBasedRLMimicEnv
from isaaclab.utils.math import subtract_frame_transforms

from simscale.utils.jparse_ik import compute_ik_jparse


class ActionRequest(Protocol):
    """Inputs and error status for one environment's batched IK request."""

    env_id: int
    target_eef_pose_dict: dict[str, torch.Tensor]
    gripper_action_dict: dict[str, torch.Tensor]
    action_noise_dict: dict[str, float] | None
    error: Exception | None


_SOURCE_JOINT_LIMIT_TOLERANCE_RAD = 1.0e-4


def _jacobian_index(arm) -> tuple[int, list[int]]:
    """Row of the arm's eef body and columns of its arm joints in the articulation Jacobian.

    PhysX omits the root body from a fixed-base Jacobian and prepends six root DOFs to a
    floating-base one.
    """
    if arm.asset.is_fixed_base:
        return arm.eef_body_id - 1, arm.arm_joint_ids
    return arm.eef_body_id, [joint_id + 6 for joint_id in arm.arm_joint_ids]


class YamMimicEnv(ManagerBasedRLMimicEnv):
    """Measured-pose J-PARSE embodiment implementation of the IsaacLab Mimic API.

    Provides the robot-kinematics half of the Mimic interface (eef pose, target-pose
    -> joint action via one J-PARSE step from the measured joints, and the inverse),
    shared by every MimicGen task. The action follows ``self.robot.layout``: per
    manipulator, its arm joint targets then one gripper column.
    """

    def get_robot_eef_pose(self, eef_name: str, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Return the current end-effector pose of one manipulator as a homogeneous transform.

        Args:
            eef_name (str): Manipulator name, e.g. ``"left_arm"``.
            env_ids (Sequence[int] | None): Environment indices. If None, returns all envs.

        Returns:
            torch.Tensor: float, shape (N, 4, 4) end-effector pose matrices.
        """
        eef_pose_w = self.robot.arm(eef_name).eef_pose_w()  # (num_envs, 7)
        if env_ids is not None:
            eef_pose_w = eef_pose_w[env_ids]
        return PoseUtils.make_pose(eef_pose_w[:, :3], PoseUtils.matrix_from_quat(eef_pose_w[:, 3:]))

    def target_eef_pose_to_action(
        self,
        target_eef_pose_dict: dict,
        gripper_action_dict: dict,
        action_noise_dict: dict | None = None,
        env_id: int = 0,
    ) -> torch.Tensor:
        """Convert target eef poses and gripper commands to one joint action.

        Uses J-PARSE differential IK to solve for ordinary EEF waypoints. An
        opt-in waypoint may carry ``mimic_joint_position_target`` metadata; that
        arm then receives the validated source joint target directly, bypassing IK.
        A manipulator missing from ``target_eef_pose_dict`` holds its measured joints.

        Args:
            target_eef_pose_dict (dict): Maps manipulator name -> target eef pose,
                float tensor of shape (4, 4).
            gripper_action_dict (dict): Maps manipulator name -> scalar gripper action.
            action_noise_dict (dict | None): Optional per-arm joint-position noise magnitude.
            env_id (int): Environment index (single-env generation assumed).

        Returns:
            torch.Tensor: float, shape (layout.dim,), columns as in ``self.robot.layout``.
        """
        device = self.device
        layout = self.robot.layout
        action = torch.zeros(layout.dim, device=device)
        noise_dict = action_noise_dict or {}

        for name in layout.names:
            arm = self.robot.arm(name)
            joint_pos = arm.asset.data.joint_pos.torch[env_id, arm.arm_joint_ids].clone()
            target_pose = target_eef_pose_dict.get(name)
            source_joint_target = getattr(target_pose, "mimic_joint_position_target", None)
            if source_joint_target is not None:
                joint_pos = self._validate_source_joint_target(arm, source_joint_target, name, env_id)
            elif target_pose is not None:
                if target_pose.dim() == 2:
                    target_pose = target_pose.unsqueeze(0)
                joint_pos = self._compute_ik(
                    arm=arm,
                    target_pose=target_pose[0],
                    initial_joint_pos=joint_pos,
                    env_id=env_id,
                )
            action[layout.arm_slice(name)] = joint_pos
            action[layout.gripper_index(name)] = torch.as_tensor(
                gripper_action_dict.get(name, 0.0), dtype=action.dtype, device=device
            ).reshape(-1)[0]

        for name in layout.names:
            sigma = noise_dict.get(name, 0.0)
            has_joint_target = getattr(
                target_eef_pose_dict.get(name), "mimic_joint_position_target", None
            ) is not None
            if sigma > 0 and not has_joint_target:
                action[layout.arm_slice(name)] += sigma * torch.randn(
                    self.robot.arm(name).manipulator.dof, device=device
                )

        return action

    def target_eef_pose_to_action_batch(self, requests: Sequence["ActionRequest"]) -> torch.Tensor:
        """Convert a tick of independent environment requests in one tensor batch.

        Cartesian arms share one SVD; explicit joint waypoints retain their
        authored-limit validator. Noise is drawn in request/arm order, exactly
        as in the scalar path, then applied in a batch. Task subclasses can opt
        into explicit-target noise and post-noise saturation using the two class
        flags below. Failed rows hold the previous command until their generator
        receives the original validation error at the queue barrier.

        Args:
            requests (Sequence[ActionRequest]): Nonempty sequence of pose,
                gripper and action-noise requests for distinct environment IDs.
                Requests are processed in sequence order; invalid rows receive
                an exception in their ``error`` field.

        Returns:
            torch.Tensor: Float32 joint/gripper commands of shape (len(requests),
            layout.dim), on the environment device and in request order.
        """
        from simscale.utils.jparse_ik import jparse_pseudo_inverse_batch

        layout = self.robot.layout
        arms = {name: self.robot.arm(name) for name in layout.names}
        ids = torch.tensor([r.env_id for r in requests], device=self.device, dtype=torch.long)
        count = len(requests)
        actions = torch.zeros((count, layout.dim), device=self.device)
        limits = {name: arm.asset.data.joint_pos_limits.torch[ids][:, arm.arm_joint_ids]
                  for name, arm in arms.items()}  # (count, dof, 2)
        parts, keys = [], []
        explicit = [set() for _ in requests]
        for name, arm in arms.items():
            asset, columns, dof = arm.asset, layout.arm_slice(name), arm.manipulator.dof
            actions[:, columns] = asset.data.joint_pos.torch[ids][:, arm.arm_joint_ids]
            actions[:, layout.gripper_index(name)] = torch.stack([
                torch.as_tensor(r.gripper_action_dict.get(name, 0.), device=self.device,
                                dtype=actions.dtype).reshape(-1)[0] for r in requests])
            direct_rows, direct_targets, active_rows = [], [], []
            for row, request in enumerate(requests):
                pose = request.target_eef_pose_dict.get(name)
                if pose is None:
                    continue
                target = getattr(pose, "mimic_joint_position_target", None)
                if target is None:
                    active_rows.append(row)
                    continue
                explicit[row].add(name)
                target = target.to(device=self.device, dtype=torch.float32).flatten()
                if target.shape != (dof,):
                    request.error = ValueError(
                        f"Expected {dof} joint targets for {name}, got {tuple(target.shape)}")
                    continue
                direct_rows.append(row)
                direct_targets.append(target)
            if direct_rows:
                targets = torch.stack(direct_targets)
                bounds = limits[name][direct_rows]
                invalid = (~torch.isfinite(targets)).any(-1) | (
                    (targets < bounds[..., 0] - _SOURCE_JOINT_LIMIT_TOLERANCE_RAD) |
                    (targets > bounds[..., 1] + _SOURCE_JOINT_LIMIT_TOLERANCE_RAD)).any(-1)
                for bad in invalid.nonzero(as_tuple=False).flatten().tolist():
                    requests[direct_rows[bad]].error = ValueError(
                        f"Source joint target for {name} contains non-finite values or violates current USD limits")
                actions[direct_rows, columns] = targets.clamp(bounds[..., 0], bounds[..., 1])
            if not active_rows:
                continue
            active_ids = ids[active_rows]
            targets = torch.stack([requests[row].target_eef_pose_dict[name].reshape(4, 4) for row in active_rows])
            base = asset.data.root_pose_w.torch[active_ids]
            jac_row, jac_columns = _jacobian_index(arm)
            pose = asset.data.body_pose_w.torch[active_ids, arm.eef_body_id]
            pos, quat = subtract_frame_transforms(base[:, :3], base[:, 3:7], pose[:, :3], pose[:, 3:7])
            goal_pos, goal_quat = subtract_frame_transforms(
                base[:, :3], base[:, 3:7], targets[:, :3, 3], PoseUtils.quat_from_matrix(targets[:, :3, :3]))
            pos_error, rot_error = PoseUtils.compute_pose_error(
                pos, quat, goal_pos, goal_quat, rot_error_type="axis_angle")
            hold = ((goal_pos - pos).norm(dim=-1) < 1e-3) & (
                PoseUtils.quat_error_magnitude(goal_quat, quat) < 1e-3)
            jac = wp.to_torch(asset.root_view.get_jacobians())[active_ids, jac_row][..., jac_columns]
            parts.append((jac, torch.cat((pos_error, rot_error), dim=-1),
                          asset.data.joint_pos.torch[active_ids][:, arm.arm_joint_ids],
                          limits[name][active_rows], hold))
            keys.append((active_rows, columns))
        if parts:
            jac, delta, joints, bounds, hold = [torch.cat(items) for items in zip(*parts)]
            correction = (jparse_pseudo_inverse_batch(jac) @ delta.double().unsqueeze(-1)).squeeze(-1)
            commands = (joints + correction.to(joints.dtype)).clamp(bounds[..., 0], bounds[..., 1])
            commands = torch.where(hold[:, None], joints, commands)
            begin = 0
            for rows, columns in keys:
                actions[rows, columns] = commands[begin:begin+len(rows)]
                begin += len(rows)
        include_explicit = getattr(self, "_batch_noise_explicit_targets", False)
        clip_noise = getattr(self, "_batch_noise_clip", False)
        if clip_noise:
            invalid = torch.zeros(count, dtype=torch.bool, device=self.device)
            for name in arms:
                joints, bounds = actions[:, layout.arm_slice(name)], limits[name]
                invalid |= (~torch.isfinite(joints)).any(-1) | (
                    (joints < bounds[..., 0] - 1e-6) | (joints > bounds[..., 1] + 1e-6)).any(-1)
            for row in invalid.nonzero(as_tuple=False).flatten().tolist():
                requests[row].error = ValueError("Nominal command exceeds authored joint limits or is non-finite")
            self._clamp_arm_columns(actions, limits)
        noise = torch.zeros_like(actions)
        for row, request in enumerate(requests):
            if request.error is not None:
                continue
            for name, arm in arms.items():
                sigma = (request.action_noise_dict or {}).get(name, 0.)
                if sigma and sigma > 0 and (include_explicit or name not in explicit[row]):
                    noise[row, layout.arm_slice(name)] = sigma * torch.randn(arm.manipulator.dof, device=self.device)
        actions += noise
        if clip_noise:
            self._clamp_arm_columns(actions, limits)
            invalid = torch.zeros(count, dtype=torch.bool, device=self.device)
            for name in arms:
                invalid |= (~torch.isfinite(actions[:, layout.arm_slice(name)])).any(-1)
            for row in invalid.nonzero(as_tuple=False).flatten().tolist():
                requests[row].error = ValueError("Non-finite noisy command")
        for row, request in enumerate(requests):
            if request.error is not None:
                actions[row] = self.action_manager.action[request.env_id]
        return actions

    def _clamp_arm_columns(self, actions: torch.Tensor, limits: dict[str, torch.Tensor]) -> None:
        """Clamp each manipulator's arm columns of ``actions`` (count, dim) to its (count, dof, 2) limits."""
        for name, bounds in limits.items():
            columns = self.robot.layout.arm_slice(name)
            actions[:, columns] = actions[:, columns].clamp(bounds[..., 0], bounds[..., 1])

    @staticmethod
    def _validate_source_joint_target(arm, target, eef_name: str, env_id: int) -> torch.Tensor:
        """Validate and return an arm-joint source target, snapping limit-scale noise."""
        dof = arm.manipulator.dof
        target = target.to(device=arm.asset.device, dtype=torch.float32).flatten()
        if target.shape != (dof,):
            raise ValueError(
                f"Expected {dof} joint targets for {eef_name}, got shape {tuple(target.shape)}"
            )
        if not torch.isfinite(target).all():
            raise ValueError(f"Source joint target for {eef_name} contains non-finite values")

        limits = arm.asset.data.joint_pos_limits.torch[env_id, arm.arm_joint_ids, :]
        lower_limits = limits[:, 0]
        upper_limits = limits[:, 1]
        outside_limits = (
            (target < lower_limits - _SOURCE_JOINT_LIMIT_TOLERANCE_RAD)
            | (target > upper_limits + _SOURCE_JOINT_LIMIT_TOLERANCE_RAD)
        )
        if outside_limits.any():
            bad_indices = torch.nonzero(outside_limits, as_tuple=False).flatten().tolist()
            raise ValueError(
                f"Source joint target for {eef_name} violates current USD limits by more than "
                f"{_SOURCE_JOINT_LIMIT_TOLERANCE_RAD:.1e} rad at joints {bad_indices}; "
                "refusing to clamp an incompatible exact-replay target"
            )
        # Source observations can drift infinitesimally beyond an authored limit because of
        # float32/physics noise. Values admitted by the tolerance are commanded at the exact
        # limit so no out-of-range target reaches the articulation controller.
        return torch.clamp(target, min=lower_limits, max=upper_limits).clone()

    def _compute_ik(
        self,
        arm,
        target_pose: torch.Tensor,
        initial_joint_pos: torch.Tensor,
        env_id: int,
    ) -> torch.Tensor:
        """Compute one-step J-PARSE IK for the arm's eef body toward ``target_pose``.

        J-PARSE selectively dampens only near-singular Jacobian directions
        (identified via SVD), maintaining full-speed motion elsewhere.
        Assumes ``num_envs=1`` for MimicGen data generation.

        Args:
            arm (Arm): Runtime arm (``self.robot.arm(name)``).
            target_pose (torch.Tensor): float, shape (4, 4), target eef pose in the world frame.
            initial_joint_pos (torch.Tensor): float, shape (dof,), current joint positions
                (returned unchanged if already at target).
            env_id (int): Environment index.

        Returns:
            torch.Tensor: float, shape (dof,), desired joint positions clamped to USD joint limits.
        """
        asset = arm.asset
        base_pose_w = asset.data.root_pose_w.torch[env_id]
        base_pos_w = base_pose_w[:3].unsqueeze(0)
        base_quat_w = base_pose_w[3:7].unsqueeze(0)

        ee_pose_w = asset.data.body_pose_w.torch[env_id, arm.eef_body_id]
        ee_pos_w = ee_pose_w[:3].unsqueeze(0)
        ee_quat_w = ee_pose_w[3:7].unsqueeze(0)
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            base_pos_w, base_quat_w, ee_pos_w, ee_quat_w
        )

        target_pos_w = target_pose[:3, 3].unsqueeze(0)
        target_rot_w = target_pose[:3, :3].unsqueeze(0)
        target_quat_w = PoseUtils.quat_from_matrix(target_rot_w)
        target_pos_b, target_quat_b = subtract_frame_transforms(
            base_pos_w, base_quat_w, target_pos_w, target_quat_w
        )

        # A seated wrist can still have substantial angular error. Do not skip
        # orientation correction merely because its position is already close.
        if (torch.norm(target_pos_b - ee_pos_b) < 1e-3
                and torch.all(PoseUtils.quat_error_magnitude(target_quat_b, ee_quat_b) < 1e-3)):
            return initial_joint_pos.clone()

        jac_row, jac_columns = _jacobian_index(arm)
        jacobians_full = wp.to_torch(asset.root_view.get_jacobians())
        jacobian = jacobians_full[env_id : env_id + 1, jac_row][..., jac_columns]  # (1, 6, dof)
        joint_pos = asset.data.joint_pos.torch[env_id : env_id + 1, arm.arm_joint_ids]  # (1, dof)

        joint_pos_des = compute_ik_jparse(
            ee_pos_b, ee_quat_b,
            target_pos_b, target_quat_b,
            jacobian, joint_pos,
        )

        joint_limits = asset.data.joint_pos_limits.torch[env_id, arm.arm_joint_ids, :]  # (dof, 2)
        return torch.clamp(joint_pos_des[0], min=joint_limits[:, 0], max=joint_limits[:, 1])

    def action_to_target_eef_pose(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return current end-effector poses as the effective targets for an applied action.

        Args:
            action (torch.Tensor): The action tensor already applied to the sim.

        Returns:
            dict[str, torch.Tensor]: Maps manipulator name -> pose, float tensor of shape (N, 4, 4).
        """
        return {name: self.get_robot_eef_pose(name, env_ids=None) for name in self.robot.layout.names}

    def actions_to_gripper_actions(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract per-arm gripper action columns from an action tensor.

        Args:
            actions (torch.Tensor): float, shape (T, dim) (single env) or (B, T, dim) (batched).

        Returns:
            dict[str, torch.Tensor]: Maps manipulator name -> gripper action column,
                shape (T, 1) or (B, T, 1).
        """
        layout = self.robot.layout
        return {name: actions[..., layout.gripper_index(name):layout.gripper_index(name) + 1]
                for name in layout.names}
