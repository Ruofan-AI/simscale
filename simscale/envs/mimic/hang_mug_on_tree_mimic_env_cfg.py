"""MimicGen configuration for the HangMugOnTree task environment.

The source-demo protocol deliberately separates the bimanual phases. The left
arm picks and transports first; the right arm performs the handover only after
the left reaches an exact demonstrated joint pose. After release, the left arm
retreats to an exact rest pose, the right arm moves to its exact rest pose, the
left arm approaches the tree, and only then may the right arm hang the mug.

Joint-space transition subtasks use the same opt-in MimicGen extensions as the
cabinet task. They attach demonstrated six-joint observations to waypoints and
bypass IK for that arm, so "rest pose" means the exact source joint vector rather
than another IK solution with the same Cartesian EEF pose.
"""

from isaaclab.envs.mimic_env_cfg import (
    MimicEnvCfg,
    SubTaskConfig,
    SubTaskConstraintConfig,
    SubTaskConstraintType,
    SubTaskConstraintCoordinationScheme,
    DataGenConfig,
)
from isaaclab.utils import configclass

from simscale.envs.tasks.hang_mug_on_tree_manager_cfg import HangMugOnTreeManagerEnvCfg

# The rolling motion signal arrives one detector window after the source left
# arm begins moving. Targeting 1.5 s after the true onset therefore means 1.5 s
# minus that window after the latched signal. The generated transition itself lasts 1 s.
LEFT_TREE_TARGET_AFTER_ONSET_S = 1.5
LEFT_TREE_INTERPOLATION_S = 1.0


@configclass
class MugSubTaskConfig(SubTaskConfig):
    """HangMug-specific opt-ins for source-indexed and joint-space subtasks."""

    source_initial_pose_only: bool = False
    source_endpoint_only: bool = False
    hold_previous_target_only: bool = False
    source_joint_mode: str | None = None
    source_joint_interpolation_commands: int | None = None
    interpolate_from_current_eef: bool = False
    source_target_signal: str | None = None
    source_target_signal_offset_steps: int = 0
    source_start_signal: str | None = None
    source_start_signal_offset_steps: int = 0
    nearest_higher_start_group: str | None = None
    nearest_higher_start_eef: str | None = None
    nearest_higher_start_search_end_signal: str | None = None
    nearest_higher_start_margin_m: float = 0.0
    # When the standard generator's --enable_live_grasp_correction flag is
    # present, preserve this carried object's source object trajectory despite
    # a different live object-to-wrist grasp at subtask entry.
    live_grasp_correction_object: str | None = None


@configclass
class HangMugOnTreeMimicEnvCfg(HangMugOnTreeManagerEnvCfg, MimicEnvCfg):
    """MimicGen config for bimanual HangMugOnTree."""

    def __post_init__(self):
        super().__post_init__()

        self.datagen_config = DataGenConfig()
        self.datagen_config.name = "hang_mug_on_tree_bimanual_mimic"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = False
        self.datagen_config.generation_num_trials = 100
        self.datagen_config.generation_select_src_per_subtask = False
        self.datagen_config.generation_select_src_per_arm = False
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True
        self.datagen_config.seed = 1

    def configure_resolved_task_config(self, cfg_yaml: dict) -> None:
        """Build the subtasks once the robot has set the control rate.

        Offsets and interpolation lengths count control steps, so they are written in
        seconds and converted at the robot's rate (YAM 30 Hz, OpenArm 40 Hz). The
        tree-approach source offset subtracts the configured motion-detector window.
        """
        steps = self.control_steps
        tree_window = steps(cfg_yaml["mimic_signals"]["left_tree_motion_started_window_s"])
        if tree_window < 2:
            raise ValueError("left_tree_motion_started_window_s must span >= 2 control steps")
        pregrasp_lead = steps(2.5)
        initial_pose_commands = steps(1.0)
        pregrasp_commands = steps(1.5)
        handover_joint_commands = steps(3.0)
        handover_commands = steps(0.83)
        left_rest_commands = steps(0.33)
        right_initial_rest_commands = steps(1.5)
        right_rest_commands = steps(1.67)
        final_commands = steps(1.5)

        left_subtasks = []

        # L0: Reproduce only the source demonstration's actual initial left-arm
        # pose in the fixed/world frame. The bookkeeping boundary makes L1 begin
        # exactly pregrasp_lead (2.5 s) before left_grasping; none of the source
        # waiting motion between frame zero and that boundary is replayed. There
        # are initial_pose_commands - 1 intermediate targets plus the endpoint: 1 s.
        left_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="left_grasping",
                first_subtask_start_offset_range=(0, 0),
                # The data-pool boundary is one past the first true signal
                # frame, so one more step makes the following subtask start at
                # grasp - pregrasp_lead.
                subtask_term_offset_range=(-(pregrasp_lead + 1), -(pregrasp_lead + 1)),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=initial_pose_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_initial_pose_only=True,
                description=f"Left arm interpolates for exactly {initial_pose_commands} commands to the source demo's initial world-frame EEF pose",
            )
        )

        # L1: Its source interval begins exactly 2.5 seconds before grasp because
        # L0's boundary becomes this subtask's start. Interpolate for 1.5 s
        # from the demonstrated initial pose to that transformed mug-relative
        # pre-grasp pose, then faithfully replay approach, grasp, and lift.
        left_subtasks.append(
            SubTaskConfig(
                object_ref="mug",
                subtask_term_signal="mug_transported",
                subtask_term_offset_range=(steps(0.17), steps(0.33)),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 0.5,
                    "rot_weight": 5.0,
                },
                action_noise=0.0009,
                # pregrasp_commands - 1 intermediate targets plus the source endpoint (1.5 s).
                num_interpolation_steps=pregrasp_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description=f"Left arm interpolates for exactly {pregrasp_commands} commands to the mug-relative pose 2.5 s before grasp, then replays approach, grasp, and lift",
            )
        )

        # L2: After the pick subtask, interpolate in joint space to the
        # demonstrated left-arm pose at the instant right handover motion is detected.
        # The source protocol keeps the left arm stationary at the handover pose while
        # the right arm begins moving, so the detector's one-second latency does not
        # change this target. handover_joint_commands - 1 intermediate commands +
        # endpoint = exactly 3 s, all bypassing IK.
        left_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="right_handover_motion_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=handover_joint_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=handover_joint_commands,
                source_target_signal="right_handover_motion_started",
                description=f"Left arm interpolates for exactly {handover_joint_commands} commands to the actual source joints at the detected right-handover-motion frame",
            )
        )

        # L3: Mug-relative hold and release, coordinated with right R2. It begins at
        # exactly right_handover_motion_started, the same source frame targeted by
        # L2, so the left arm never rewinds into the detector's preceding window.
        # Both coordinated arms use the same 0.83 s live-EEF interpolation so
        # their waypoint streams remain synchronized; for the left this is a smooth
        # re-anchoring/hold while the right performs the meaningful approach.
        left_subtasks.append(
            MugSubTaskConfig(
                object_ref="mug",
                subtask_term_signal="left_released",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 0.5,
                    "rot_weight": 5.0,
                },
                action_noise=0.0,
                # Mimic's setting is one below executed commands.
                num_interpolation_steps=handover_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                interpolate_from_current_eef=True,
                nearest_higher_start_group="right_handover",
                nearest_higher_start_eef="right_arm",
                description="Left arm holds the mug and releases during the coordinated right-arm handover approach",
            )
        )

        # L4: Preserve the mug-relative backward retreat through the detected onset
        # of right-arm retreat. Do not backdate this boundary by the rolling-window
        # length: fast motion can trigger the detector before a full window elapses,
        # which would move this boundary before left_released and invalidate the demo.
        left_subtasks.append(
            SubTaskConfig(
                object_ref="mug",
                subtask_term_signal="right_retreat_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 0.5,
                    "rot_weight": 5.0,
                },
                action_noise=0.0009,
                num_interpolation_steps=steps(0.33),
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Left arm replays its mug-relative retreat through the detected onset of right-arm retreat",
            )
        )

        # L5: After the mug-relative retreat, reproduce the exact left
        # joint pose from the source frame where the right arm starts retreating.
        # That frame is the demonstrated left rest pose. left_rest_commands - 1
        # intermediate commands plus the endpoint give 0.33 s.
        left_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                # This later raw signal gives MimicGen a valid non-overlapping
                # bookkeeping boundary. source_target_signal below still selects
                # the exact left joints at right_retreat_started.
                subtask_term_signal="left_tree_motion_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=left_rest_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=left_rest_commands,
                source_target_signal="right_retreat_started",
                description=f"Left arm interpolates for exactly {left_rest_commands} commands to its actual source rest joints at right-retreat onset",
            )
        )

        # L6: Continue commanding the exact same source-joint target as L5 while
        # the right arm interpolates to rest. Do not use hold_previous_endpoint:
        # L5's bookkeeping boundary is left_tree_motion_started, whose preceding
        # source frame is already part of the later tree motion and caused the
        # observed upward/downward bumps. A one-command joint interpolation emits
        # the exact right_retreat_started target again; the sequential L7 gate then
        # repeats that exact waypoint until the right arm finishes.
        left_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="right_rest_gate_done",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=1,
                source_target_signal="right_retreat_started",
                description="Left arm holds the exact L5 source-joint rest target while the right arm returns to rest",
            )
        )

        # L7: In one second, transform from the live left-rest pose to the
        # tree-relative source pose 1.5 seconds after true left-tree motion onset.
        # The detector itself is delayed by its rolling window, hence the offset
        # of 1.5 s minus that window from left_tree_motion_started. Then replay the
        # remaining tree-relative source motion through right_motion_started.
        # The right arm is held at exact rest throughout. L8 uses a distinct
        # one-step signal because consecutive raw termination signals must increase.
        left_subtasks.append(
            MugSubTaskConfig(
                object_ref="mug_tree",
                subtask_term_signal="right_motion_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 3.0,
                    "rot_weight": 1.0,
                },
                action_noise=0.0018,
                num_interpolation_steps=steps(LEFT_TREE_INTERPOLATION_S),
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                interpolate_from_current_eef=True,
                source_start_signal="left_tree_motion_started",
                source_start_signal_offset_steps=steps(LEFT_TREE_TARGET_AFTER_ONSET_S) - tree_window,
                description="Left arm interpolates for 1 s to the tree-relative pose 1.5 s after source motion begins, then replays in the tree frame",
            )
        )

        # L8: One live target command after L7. Its completion unlocks right R7;
        # separating this marker from L7 avoids assigning two constraints to L7.
        left_subtasks.append(
            MugSubTaskConfig(
                object_ref="mug_tree",
                subtask_term_signal="left_tree_approach_gate_done",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 2, "pos_weight": 3.0, "rot_weight": 1.0},
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                hold_previous_target_only=True,
                description="One-command left camera-pose gate that unlocks right tree approach",
            )
        )

        # L9: Hold the exact live left-arm joint pose while the right arm approaches,
        # hangs the mug, releases, and moves clear. This deliberately discards any
        # incidental left-arm waiting motion from the source demonstration.
        left_subtasks.append(
            MugSubTaskConfig(
                object_ref="mug_tree",
                subtask_term_signal="mug_hung",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 2, "pos_weight": 3.0, "rot_weight": 1.0},
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                hold_previous_target_only=True,
                description="Left arm holds exact live joints while the right arm performs the tree hang",
            )
        )

        # L10: After the right arm releases and finishes its post-hang backward
        # replay, interpolate both arms concurrently to their exact demonstrated
        # final joints. This arm is held at its exact L9 target by SEQ(R8->L10)
        # until the shared post-hang gate opens. final_commands - 1 intermediate
        # commands plus the endpoint give exactly 1.5 s.
        left_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="mug_hung",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=final_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=final_commands,
                description=f"Left arm interpolates for exactly {final_commands} commands to its final source joints after right post-hang retreat",
            )
        )

        self.subtask_configs["left_arm"] = left_subtasks

        right_subtasks = []

        # R0: Acquire the demonstrated right-arm pickup/rest joints exactly. The
        # source protocol keeps this pose unchanged through left pickup and transport.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="mug_transported",
                first_subtask_start_offset_range=(0, 0),
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=right_initial_rest_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=right_initial_rest_commands,
                description="Right arm acquires the exact source rest joints during left pickup",
            )
        )

        # R1: One-command exact-joint gate. SEQ(L2->R1) freezes this endpoint
        # until the left arm has completed its three-second joint interpolation.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="right_handover_motion_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="hold_previous_endpoint",
                description="Right arm holds exact source rest joints until left handover interpolation finishes",
            )
        )

        # R2: Interpolate from the live right-arm rest pose to the mug-relative
        # source pose at right_handover_motion_started (approximately one second
        # after source right motion begins), then replay grasp/release through
        # left_released. Dynamically skip to the nearest transformed handover
        # source waypoint whose right wrist is above the live wrist, preventing an
        # initial downward move. Starting both coordinated arms at that source frame
        # and using the same 0.83 s interpolation keeps their streams aligned.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="mug",
                subtask_term_signal="left_released",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 0.5,
                    "rot_weight": 5.0,
                },
                action_noise=0.0,
                # Mimic's setting is one below executed commands.
                num_interpolation_steps=handover_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                interpolate_from_current_eef=True,
                nearest_higher_start_group="right_handover",
                nearest_higher_start_eef="right_arm",
                description="Right arm approaches and grasps the mug through the coordinated left release",
            )
        )

        # R3: Capture and hold the live generated handover endpoint. No source waiting
        # or retreat motion is replayed while left L4/L5 moves back to exact rest.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="mug",
                subtask_term_signal="right_retreat_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 0.5,
                    "rot_weight": 5.0,
                },
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                hold_previous_target_only=True,
                description="Right arm holds its live handover pose while the left arm retreats to rest",
            )
        )

        # R4: Once left L5 has completed, interpolate for exactly 1.67 s to the
        # demonstrated right joints at left-tree-motion onset. This is the right rest
        # pose while holding the mug. R5 ends on a distinct one-step gate signal.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="left_tree_motion_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=right_rest_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=right_rest_commands,
                source_target_signal="left_tree_motion_started",
                description=f"Right arm interpolates for exactly {right_rest_commands} commands to its actual source rest joints while holding the mug",
            )
        )

        # R5: One exact-joint completion command. Its completion releases left L7;
        # the separate R6 hold then keeps the same joints during the left approach.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="right_rest_gate_done",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="hold_previous_endpoint",
                description="One-command exact right-rest gate that unlocks left tree approach",
            )
        )

        # R6: Hold exact right rest while the left arm approaches the mug tree.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="right_motion_started",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_joint_mode="hold_previous_endpoint",
                description="Right arm holds exact rest joints while the left arm moves to its tree camera pose",
            )
        )

        # R7: Tree-relative approach, hang, release, and 0.5 s post-hang arm-away
        # replay. Use 0.83 s of standard Cartesian interpolation when entering the
        # tree frame. SEQ(L8->R7) keeps its first target frozen until the left tree
        # approach and one-command completion gate have finished.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="mug_tree",
                live_grasp_correction_object="mug",
                subtask_term_signal="post_hang_arm_away_done",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 2, "pos_weight": 3.0, "rot_weight": 3.0},
                action_noise=0.0018,
                num_interpolation_steps=steps(0.83),
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                interpolate_from_current_eef=True,
                description="After left camera approach completes, right arm approaches the tree, hangs the mug, releases, and moves clear",
            )
        )

        # R8: One live endpoint command after R7. Its completion unlocks left home
        # return without assigning a second constraint to R7.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="mug_tree",
                subtask_term_signal="post_hang_gate_done",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 2, "pos_weight": 3.0, "rot_weight": 3.0},
                action_noise=0.0,
                num_interpolation_steps=0,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                hold_previous_target_only=True,
                description="One-command post-hang gate that unlocks left home return",
            )
        )

        # R9: R8 completes only after the release and 0.5 s tree-relative backward
        # replay. Then interpolate to the exact demonstrated final right-arm joints
        # with the same 1.5 s duration as left L10.
        right_subtasks.append(
            MugSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal="mug_hung",
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=final_commands - 1,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=final_commands,
                description=f"Right arm interpolates for exactly {final_commands} commands to its final source joints after post-hang retreat",
            )
        )

        self.subtask_configs["right_arm"] = right_subtasks

        self.task_constraint_configs = [
            # Right R1 remains an exact-joint hold until the left reaches its exact
            # demonstrated handover joints.
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("left_arm", 2), ("right_arm", 1)],
                constraint_type=SubTaskConstraintType.SEQUENTIAL,
            ),
            # L3 and R2 share the same mug-frame transform during handover.
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("left_arm", 3), ("right_arm", 2)],
                constraint_type=SubTaskConstraintType.COORDINATION,
                coordination_scheme=SubTaskConstraintCoordinationScheme.TRANSFORM,
                coordination_synchronize_start=True,
            ),
            # Right R4 holds the live handover pose until left L5 has completed the
            # exact 0.33 s left-rest interpolation.
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("left_arm", 5), ("right_arm", 4)],
                constraint_type=SubTaskConstraintType.SEQUENTIAL,
            ),
            # R5 completes only after R4; its one command releases left L7 while R6
            # continues holding the exact right rest joints.
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("right_arm", 5), ("left_arm", 7)],
                constraint_type=SubTaskConstraintType.SEQUENTIAL,
            ),
            # L8 completes only after the left tree approach; right R7 remains at
            # its first held target until that one-command marker completes.
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("left_arm", 8), ("right_arm", 7)],
                constraint_type=SubTaskConstraintType.SEQUENTIAL,
            ),
            # R8 marks completion of R7 and releases L10 after the hang.
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("right_arm", 8), ("left_arm", 10)],
                constraint_type=SubTaskConstraintType.SEQUENTIAL,
            ),
        ]

        print(f"[INFO] HangMugOnTreeMimicEnvCfg initialized:")
        print(f"  - Signals: left_grasping -> mug_transported -> right_handover_motion_started "
              f"-> both_grasping -> left_released -> handover_done -> right_retreat_started "
              f"-> left_tree_motion_started -> right_rest_gate_done -> right_motion_started "
              f"-> left_tree_approach_gate_done -> mug_hung -> post_hang_arm_away_done "
              f"-> post_hang_gate_done")
        print(f"  - Left arm:  {len(left_subtasks)} subtasks "
              f"(initial-world[{initial_pose_commands}cmd], "
              f"pregrasp[{pregrasp_commands}cmd@grasp-{pregrasp_lead}]+grasp+lift, "
              f"handover-joints[{handover_joint_commands}cmd], handover, retract, "
              f"left-rest-joints[{left_rest_commands}cmd], left-rest-hold, tree-approach, "
              f"tree-approach-gate, exact-static-hold, final-joints[{final_commands}cmd])")
        print(f"  - Right arm: {len(right_subtasks)} subtasks "
              f"(initial-rest, handover-gate, handover, live-hold, "
              f"right-rest-joints[{right_rest_commands}cmd], right-rest-gate, right-rest-hold, "
              f"tree-hang, post-hang-gate, final-joints[{final_commands}cmd])")
        print("  - Constraints: SEQ(L2->R1), COORD(L3<->R2), SEQ(L5->R4), "
              "SEQ(R5->L7), SEQ(L8->R7), SEQ(R8->L10)")
