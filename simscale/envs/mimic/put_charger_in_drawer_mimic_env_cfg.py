"""MimicGen subtasks for putting a charger in a drawer.

The left arm grasps in the charger's frame. Drawer opening, placement, and
closing follow the cabinet's frame so the motion adapts to its starting pose.
The arms interpolate to recorded joint poses between phases and wait for each
other at handover points.

The left arm approaches, grasps, lifts, places, releases, and returns to rest.
The right arm approaches the handle, opens the drawer, waits for placement,
then closes it and returns to rest. Subtask signals mark the boundaries; the
sequential constraints coordinate the two arms.
"""

from isaaclab.envs.mimic_env_cfg import (
    DataGenConfig,
    MimicEnvCfg,
    SubTaskConfig,
    SubTaskConstraintConfig,
    SubTaskConstraintType,
)
from isaaclab.utils import configclass

from simscale.envs.tasks.put_charger_in_drawer_manager_cfg import (
    PutChargerInDrawerManagerEnvCfg,
)


@configclass
class CabinetSubTaskConfig(SubTaskConfig):
    """PutCharger-specific opt-ins for source-indexed and joint-space subtasks."""

    source_initial_pose_only: bool = False
    source_endpoint_only: bool = False
    hold_previous_target_only: bool = False
    source_joint_mode: str | None = None
    source_joint_interpolation_commands: int | None = None
    fixed_joint_target: tuple[float, float, float, float, float, float] | None = None
    interpolate_from_current_eef: bool = False
    source_target_signal: str | None = None
    source_target_signal_offset_steps: int = 0
    source_start_signal: str | None = None
    source_start_signal_offset_steps: int = 0
    dynamic_forward_start_object_ref: str | None = None
    dynamic_forward_start_search_start_signal: str | None = None
    dynamic_forward_start_search_end_signal: str | None = None
    dynamic_forward_start_margin_m: float = 0.0
    dynamic_forward_start_min_eefs: int = 2
    dynamic_forward_start_require_forward: bool = True


@configclass
class PutChargerInDrawerMimicEnvCfg(PutChargerInDrawerManagerEnvCfg, MimicEnvCfg):
    """MimicGen config for bimanual PutChargerInDrawer - Pattern Y."""

    def __post_init__(self):
        super().__post_init__()

        self.datagen_config = DataGenConfig()
        self.datagen_config.name = "put_charger_in_drawer_bimanual_mimic"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = False
        self.datagen_config.generation_num_trials = 100
        self.datagen_config.generation_select_src_per_subtask = False
        self.datagen_config.generation_select_src_per_arm = False
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True
        self.datagen_config.seed = 1

    def configure_resolved_task_config(self, cfg_yaml: dict) -> None:
        """Apply the cabinet settings, then build the subtasks at the robot's control rate.

        Offsets and interpolation lengths count control steps, so they are written in
        seconds and converted at the robot's rate (YAM 30 Hz, OpenArm 40 Hz).
        """
        super().configure_resolved_task_config(cfg_yaml)
        steps = self.control_steps
        pregrasp_lead = steps(2.5)
        rest_commands = steps(1.5)
        observation_commands = steps(0.5)
        placement_commands = steps(0.5)
        end_rest_commands = steps(2.0)
        right_rest_commands = steps(1.0)
        right_start_offset = steps(0.5)
        final_commands = steps(1.5)

        left_subtasks = []

        # L0: Retain only the source demo's actual initial left EEF pose. The
        # nominal boundary is exactly pregrasp_lead (2.5 s) before left_grasping, which
        # makes L1 start there, but no source target frames in that interval are
        # replayed. The 1 s setting yields one more command for the endpoint.
        left_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="left_grasping",
                first_subtask_start_offset_range=(0, 0),
                # The data-pool termination boundary is one-past the first true
                # signal frame, so one more step selects grasp_frame - pregrasp_lead exactly.
                subtask_term_offset_range=(-(pregrasp_lead + 1), -(pregrasp_lead + 1)),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=steps(1.0),
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_initial_pose_only=True,
                description="Left arm interpolates only to the source demo's actual initial EEF pose; no world-frame source trajectory is replayed",
            )
        )

        # L1: Directly interpolate from the demonstrated initial pose to the live
        # charger-transformed source target exactly 2.5 s before grasp, then replay
        # approach + grasp + lift in charger frame. The configured 2 s of interpolation
        # steps yield one more command for the endpoint.
        # offset=(0,0) is tight because
        # charger_in_drawer_xy can fire only 3-5 frames after charger_lifted in
        # some demos; a wider offset violates the L1->L2 sanity check.
        left_subtasks.append(
            SubTaskConfig(
                object_ref="charger",
                subtask_term_signal="charger_lifted",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 0.5,
                    "rot_weight": 5.0,
                },
                action_noise=0.003,
                num_interpolation_steps=steps(2.0),
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description=f"Left arm uses {steps(2.0)} interpolation steps to reach the charger-relative source pose 2.5 s before grasp, then replays approach + grasp + lift in charger frame",
            )
        )

        # L2: Ignore the source return-to-rest motion and move directly to the
        # task's canonical observation-rest joints. The one-step causal source
        # boundary exists only to keep this subtask distinct from L3; endpoint-only
        # discards that source EEF motion. EEF IK is bypassed for every command.
        left_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="post_lift_source_boundary",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                # rest_commands - 1 intermediate commands + endpoint = 1.5 s.
                num_interpolation_steps=rest_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=rest_commands,
                fixed_joint_target=(0.0, 0.0, 0.17453292519943295, 0.0, 0.0, 0.0),
                description="Left arm interpolates for exactly 1.5 s to canonical rest joints [0, 0, 10deg, 0, 0, 0]",
            )
        )

        # L3: Precompute the source post-pick observation motion in the current
        # cabinet frame. Among its transformed waypoints, choose the Cartesian
        # position nearest to the live link_6 pose reached by L2. Interpolate there
        # for 0.5 s, then replay through right-motion onset. This
        # reproduces the source's downward-looking observation pose without its
        # source-specific return-to-rest path.
        left_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="cabinet",
                subtask_term_signal="right_motion_started",
                subtask_term_offset_range=(0, 0),
                dynamic_forward_start_object_ref="charger",
                dynamic_forward_start_search_end_signal="right_motion_started",
                dynamic_forward_start_margin_m=0.0,
                dynamic_forward_start_min_eefs=1,
                dynamic_forward_start_require_forward=False,
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 1.5,
                    "rot_weight": 2.0,
                },
                action_noise=0.003,
                # observation_commands - 1 intermediate commands + endpoint = 0.5 s.
                num_interpolation_steps=observation_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                interpolate_from_current_eef=True,
                description="Left arm interpolates for 0.5 s from canonical rest to the nearest cabinet-frame observation waypoint, then replays until right-motion onset",
            )
        )

        # L4: Hold the final cabinet-relative observation pose while the right arm
        # operates the drawer. Runtime SEQ(R2->L5) keeps this hold active until the
        # complete right-arm drawer-opening trajectory has finished.
        left_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="drawer_opened",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                hold_previous_target_only=True,
                description="Left arm holds its final cabinet-frame observation target while the right arm opens the drawer",
            )
        )

        # L5: Transform the active source placement trajectory into the current
        # cabinet frame and select its nearest forward waypoint. Forward is the
        # horizontal direction from the currently held charger toward the cabinet;
        # both the transformed charger and left link_6 must have non-negative
        # progress along it. Restricting the scan to placement-motion onset through
        # the frame before gripper release skips source waiting without ever
        # skipping the opening command. The interpolation is seeded from the live
        # EEF pose because L4 held its live target while source Cartesian metadata
        # advanced. SEQ(R2->L5) makes it begin immediately after R2 finishes.
        left_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="cabinet",
                subtask_term_signal="left_gripper_released",
                subtask_term_offset_range=(0, 0),
                dynamic_forward_start_object_ref="charger",
                dynamic_forward_start_search_start_signal="left_placement_motion_started",
                dynamic_forward_start_search_end_signal="left_gripper_released",
                dynamic_forward_start_margin_m=0.0,
                dynamic_forward_start_min_eefs=1,
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 1.5,
                    "rot_weight": 2.0,
                },
                action_noise=0.003,
                # MimicGen adds the endpoint to this count: placement_commands - 1
                # + endpoint = exactly 0.5 s.
                num_interpolation_steps=placement_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                interpolate_from_current_eef=True,
                description=f"Left arm interpolates for exactly {placement_commands} commands from its live held pose to the nearest forward cabinet-relative placement waypoint, then replays through release",
            )
        )

        # L6: Continue from the source frame immediately after the gripper-opening
        # frame consumed by L5 and replay exactly 1 s of post-release source steps in
        # cabinet frame. No redirected start or interpolation is needed.
        left_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="cabinet",
                subtask_term_signal="left_post_release_replay_done",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 1.5,
                    "rot_weight": 2.0,
                },
                action_noise=0.003,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Left arm replays exactly 1 s of post-release retreat in cabinet frame",
            )
        )

        # L7: Return in joint space to the left-arm pose at the source demo's first
        # drawer_closed frame. MimicGen adds the endpoint to the interpolation count,
        # so end_rest_commands - 1 intermediate steps + endpoint = exactly 2 s.
        # This is the last left subtask; after it finishes, MimicGen repeats its final
        # waypoint while the right arm completes, preserving the exact rest joints.
        left_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal=None,
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=end_rest_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=end_rest_commands,
                source_target_signal="drawer_closed",
                source_target_signal_offset_steps=0,
                description=f"Left arm interpolates for exactly {end_rest_commands} commands to its actual source joints at drawer_closed, then holds that end rest pose",
            )
        )

        self.subtask_configs["left_arm"] = left_subtasks

        right_subtasks = []

        # R0: Acquire the demonstrated right-arm rest joints exactly, then finish.
        # R1 is generated next and its sequential gate repeats this exact endpoint
        # while the left arm picks, lifts, reaches canonical rest, and replays its
        # cabinet-relative observation motion.
        right_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="charger_lifted",
                first_subtask_start_offset_range=(0, 0),
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                # right_rest_commands - 1 intermediate steps + endpoint = exactly 1 s.
                num_interpolation_steps=right_rest_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=right_rest_commands,
                description=f"Right arm interpolates for exactly {right_rest_commands} commands to its actual source rest joints at charger_lifted",
            )
        )

        # R1: One-command exact-joint gate. It nominally occupies the source interval
        # charger_lifted -> right_motion_started, but endpoint-only removes that replay
        # and hold_previous_endpoint commands the source joints at charger_lifted. The
        # SEQ(L3->R1) constraint freezes its first waypoint until the left arm has
        # reached and replayed its cabinet-relative observation pose.
        right_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="right_motion_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="hold_previous_endpoint",
                description="Right arm holds exact source rest joints until left L3 finishes, then releases the gate in one command",
            )
        )

        # R2: Cabinet-frame approach + grasp + complete drawer-pull. Skip the source
        # motion before that pose and transition directly to the
        # source pose 0.5 s after right_motion_started. Do not stop at drawer_opened,
        # which is merely the 5 cm task threshold: replay continues until the source
        # left arm begins its placement motion, the demonstrated handoff after the
        # right arm has fully opened the drawer. The zero end offset prevents source
        # wait frames from leaking across that handoff. The 1 s transition begins
        # only after R1 unlocks and is seeded from the live EEF pose held by the right
        # arm, not R1's otherwise-stale Cartesian metadata.
        right_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="cabinet",
                subtask_term_signal="left_placement_motion_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 1.5,
                    "rot_weight": 2.0,
                },
                action_noise=0.003,
                num_interpolation_steps=steps(1.0),
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                interpolate_from_current_eef=True,
                source_start_signal="right_motion_started",
                source_start_signal_offset_steps=right_start_offset,
                description="Right arm transitions from its live held pose to right_motion_started+0.5 s, then replays approach + grasp + the complete source drawer-pull through left-placement onset in cabinet frame",
            )
        )

        # R3: One exact live joint hold captured after R2's final generated handle
        # target. No source frames from left_placement_motion_started through
        # charger_placed are replayed. R4's sequential gate then repeats this command
        # until left L7 has finished.
        right_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="cabinet",
                subtask_term_signal="charger_placed",
                subtask_term_offset_range=(0, steps(0.17)),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 1.0,
                    "rot_weight": 3.0,
                },
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                hold_previous_target_only=True,
                description="Right arm holds its exact live handle joints after R2; source waiting motion is not replayed",
            )
        )

        # R4: Cabinet-frame close + release + one second of post-release replay.
        # Gripper is still around the handle from R2/R3, so no re-grasp is needed.
        # Source waiting after charger placement is skipped: replay begins at the
        # rolling prismatic-joint signal that detects 1 cm of closing over 1 s.
        # SEQ(L7->R4) holds the live handle pose until the left arm has completed
        # its full joint-space backward interpolation. The short transition is
        # seeded from that live held right EEF pose.
        right_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="cabinet",
                subtask_term_signal="right_post_release_replay_done",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 1.0,
                    "rot_weight": 3.0,
                },
                action_noise=0.003,
                num_interpolation_steps=steps(0.17),
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                interpolate_from_current_eef=True,
                source_start_signal="drawer_closing_started",
                source_start_signal_offset_steps=0,
                description="After left L7 finishes, right arm transitions from its live handle pose to drawer_closing_started and replays close, release, and 1 s retreat in cabinet frame",
            )
        )

        # R5: Reproduce the source demo's final actual six-joint pose exactly.
        # MimicGen's interpolation count excludes its endpoint, so final_commands - 1
        # intermediate steps plus the endpoint produce exactly 1.5 s of interpolation
        # commands. One target hold follows because the LeRobot recorder drops the
        # final episode action; both simulation and the saved dataset then retain q.
        right_subtasks.append(
            CabinetSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal=None,
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=final_commands - 1,
                num_fixed_steps=1,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=final_commands,
                description=f"Right arm interpolates for exactly {final_commands} commands to the source demo's final actual six-joint pose, then holds it for recorder alignment",
            )
        )

        self.subtask_configs["right_arm"] = right_subtasks

        # No subtask appears on both sides of two constraints: Isaac MimicGen stores
        # one runtime constraint per (arm, subtask), so chained reuse would overwrite
        # the L3->right gate. The dedicated R1 gate avoids that ambiguity.
        self.task_constraint_configs = [
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("left_arm", 3), ("right_arm", 1)],
                constraint_type=SubTaskConstraintType.SEQUENTIAL,
            ),
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("right_arm", 2), ("left_arm", 5)],
                constraint_type=SubTaskConstraintType.SEQUENTIAL,
            ),
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("left_arm", 7), ("right_arm", 4)],
                constraint_type=SubTaskConstraintType.SEQUENTIAL,
            ),
        ]

        print(
            "[INFO] PutChargerInDrawerMimicEnvCfg initialized "
            f"({len(left_subtasks)}+{len(right_subtasks)} subtasks):"
        )
        print(
            "  - Signals: left_grasping -> charger_lifted -> "
            "post_lift_source_boundary -> right_motion_started -> drawer_opened -> "
            "left_placement_motion_started -> charger_in_drawer_xy -> "
            "left_gripper_released -> left_post_release_replay_done -> "
            "charger_placed -> drawer_closing_started -> drawer_closed -> "
            "right_gripper_released -> right_post_release_replay_done"
        )
        print(
            f"  - Left arm:  {len(left_subtasks)} subtasks "
            f"(initial-pose-only[fixed,grasp-{pregrasp_lead}], "
            f"direct-to-charger[{steps(2.0)}interp]+grasp+lift, "
            f"canonical rest[fixed-joint,{rest_commands}cmd], "
            f"observation[cabinet,nearest,{observation_commands}cmd,end=right_motion_started], "
            f"live-target hold[to=drawer_opened], "
            f"dynamic-forward place+release[cabinet,{placement_commands}cmd,live-start,gated-after=R2], "
            f"post-release 1s replay[cabinet], "
            f"end rest[source-joint,target=drawer_closed,{end_rest_commands} commands])"
        )
        print(
            f"  - Right arm: {len(right_subtasks)} subtasks "
            f"(rest joints[{right_rest_commands}cmd], exact joint gate[SEQ after L3], "
            f"approach+grasp+full-open[cabinet,start=right_motion_started+{right_start_offset},"
            f"end=left_placement_motion_started,live-start], "
            f"hold-handle[exact-R2-target,no-source-replay], "
            f"push-close+release+1s[cabinet,start=drawer_closing_started,gated-after=L7], "
            f"final source joints[{final_commands} commands])"
        )
        print(
            "  - Constraints: SEQ(L3->R1-gate), SEQ(R2->L5), SEQ(L7->R4)"
        )
