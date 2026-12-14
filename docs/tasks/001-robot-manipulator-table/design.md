# 001 Robot manipulator table: design

Reviewed against: `docs/tasks/001-robot-manipulator-table/prd.md` b25492b9316b1f86f599acf5d8ace334689fd938

## Answer

Parse a manipulator table from `simscale/configs/robot/yam.yaml` into frozen records, and resolve names to PhysX indices once at startup. Generic code then reads only the records and the indices. The task has 19 work items that merge in number order. Work item 001.1 records the YAM baseline before any other change, and each later work item runs that baseline check.

## Data shapes

All records are frozen dataclasses in `simscale/robot/manipulator.py`. Each one checks its values in `__post_init__` and raises `ValueError` that names the bad value.

| Type | Field | Type and unit |
| --- | --- | --- |
| `Side` | enum | `LEFT`, `RIGHT` |
| `GripperSpec` | `command_joint` | `str` |
| | `mirror_joints` | `tuple[str, ...]` |
| | `open_m` | `float`, metres. Not equal to `closed_m`. |
| | `closed_m` | `float`, metres |
| `FingerSpec` | `key` | `str` |
| | `path` | `str`, prim path relative to the articulation root. Its last segment is the body name. |
| | `keypoints_m` | `tuple[tuple[float, float, float], ...] \| None`, metres in the finger frame |
| `Manipulator` | `name` | `str`, the table key, such as `left_arm` |
| | `side` | `Side` |
| | `articulation` | `str`, a key of the articulation table |
| | `arm_joints` | `tuple[str, ...]`, at least 1 |
| | `gripper` | `GripperSpec` |
| | `eef_body` | `str` |
| | `attach_body` | `str` |
| | `fingers` | `tuple[FingerSpec, ...]`, at least 1 |
| | `home_rad` | `tuple[float, ...]`, radians, 1 value for each arm joint |
| `ArticulationSpec` | `name` | `str` |
| | `prim_root` | `str` |
| | `position_m` | `tuple[float, float, float]`, metres in the world frame |
| | `quaternion_wxyz` | `tuple[float, float, float, float]`, unit length |
| `SimulationSpec` | `physics_dt_s` | `float`, seconds, above 0 |
| | `decimation` | `int`, at least 1 |
| `ManipulatorIndices` | `arm_joint_ids` | `tuple[int, ...]`, PhysX order |
| | `gripper_joint_id` | `int` |
| | `mirror_joint_ids` | `tuple[int, ...]` |
| | `eef_body_id` | `int` |
| | `attach_body_id` | `int` |
| | `finger_body_ids` | `tuple[int, ...]` |
| `ActionLayout` | `manipulators` | `tuple[Manipulator, ...]`. The layout derives `dim`, each arm slice, and each gripper column from it. |

A `Manipulator` also rejects a joint name that it repeats. A robot rejects 2 manipulators with the same side.

`GripperSpec` gives `closure(position_m)`, which is 0 at open and 1 at closed. It gives `position_m(closure)`, the inverse. It gives `closing_sign`, which is +1 when `closed_m > open_m`, otherwise -1. It gives `is_closer(a_m, b_m)` and `clamp_closing(command_m, limit_m)`, which limits a command so that it closes no further than `limit_m`. Each grasp check and each gripper command uses these methods. This makes T10 a test of pure functions.

`resolve_indices(manipulators, joint_names, body_names)` takes all manipulators of one articulation. It raises one `ValueError` that names each missing name of each manipulator.

The YAM names in data files keep their current values:

- The HDF5 observation keys are `<manipulator name>_joint_pos` and `<side>_gripper_state`, such as `left_arm_joint_pos` and `left_gripper_state`.
- The LeRobot feature names are `<side>_joint<n>.pos` for arm joint `n`, counted from 1 in table order. The gripper feature is `<side>_finger.pos`.
- `<side>_finger.pos` holds the position of the command joint of that side's gripper. This is the meaning of "the joint that its name gives" in T14. For YAM, the command joint is `left_finger` on both arms, as at `2daf695`.

## Designs compared

| Design | Cost | Label |
| --- | --- | --- |
| A. A manipulator table in the robot config, parsed into frozen records. Generic code reads records and indices that are resolved once at startup. | About 4,000 changed lines in 19 work items, from the stack diffs below. Each new robot adds 1 YAML table and 1 builder. | `estimate` |
| B. Keep positional constants, but move them into 1 layout class for each robot, such as `YamActionLayout` and `OpenArmActionLayout`. | Each of the about 70 sites in the inventory still needs the right class. Each new robot adds a class and a branch at each site that differs. A missing branch reads the wrong joint with no error. | `inferred` from the inventory |
| C. Use Isaac Lab `SceneEntityCfg` joint and body name patterns at each site, with no table. | Each site repeats the YAM names, so a new robot edits each site. Isaac Lab has no record for the action layout or the gripper direction, so R2 and R4 need their own code anyway. | `inferred` from the inventory |

The inventory lists each site that indexes a joint, body, or action vector at a fixed position. It also lists each site that names a YAM joint, body, or articulation. It was made with `git grep` on `origin/main` at `d1d1146`. It has about 70 sites in 25 files under `simscale/` and `scripts/`.

## Chosen design and why

Design A is the only one where a new robot edits no file outside its robot package and its config. That is T11. In A, each joint and body name has one owner, the table, and each index has one place that makes it, `resolve_indices`. A wrong name fails at startup, as R5 asks. B and C keep the YAM facts at each site, so a new robot still edits generic code.

The stack branches `stack/03` to `stack/21` on `origin` hold a first version of design A. The work items reuse that code with these changes:

- The records use units in their field names and a `Side` enum, as `AGENTS.md` asks.
- `ActionLayout` is a frozen dataclass.
- `resolve_indices` reports the missing names of all manipulators, not only the first one. This is T8.
- Each new type and method arrives in the first work item that uses it outside a test.
- `SimulationSpec` drops `use_newton_actuators`, `enhanced_determinism`, and `device`. Only OpenArm needs them, and OpenArm is out of scope.
- Work item 001.9 moves the sysid time step with the robot timing. At `stack/10-robot-timing:simscale/sysid/task_settings.py:50`, sysid still reads `sim.dt`, which that branch removes. This is `verified` by `git show` on that line.
- The task fixes the sites that the stack does not fix before `stack/76`. Examples are `simscale/robot/bimanual_robot.py:26`, `simscale/sysid/numerics.py:46`, and the eef keys in the 3 Mimic env configs.

## Module boundaries

| Module | Owns | Parses external data |
| --- | --- | --- |
| `simscale/configs/robot/yam.yaml` | The YAM articulation table, manipulator table, and simulation timing. | No |
| `simscale/robot/manipulator.py` | The records, `resolve_indices`, `ActionLayout`. It imports no Isaac Lab module. | No |
| `simscale/robot/spec.py` | `RobotSpec`. It reads the robot YAML and builds the records. | Yes. This is the only parser of the robot YAML. |
| `simscale/robot/registry.py` | The map from a robot name to its articulation builder. | No |
| `simscale/robot/yam/` | The YAM articulation builder and YAM asset files. YAM names may appear only here and in `yam.yaml`. | No |
| `simscale/robot/robot.py` | The runtime arms. It calls `resolve_indices` once at startup. | No |
| Generic code under `simscale/` and `scripts/` | Reads records from `RobotSpec` and indices from the runtime arms. | No |
| `scripts/checks/check_yam_baseline.py` | The Isaac Sim check for T12 to T16. | Yes. It reads the action file and the golden file. |

`packages/joylo`, `packages/robot_control`, and `scripts/run_yam_hardware.py` are out of scope, as `prd.md` says. T11 does not check them.

## Checks

Each command runs from the repo root. Each test is `proposed` until its work item adds it. The Isaac Sim check runs on the CPU device with the `isaac_rtx` camera renderer and the grasp clamp on. Work item 001.1 proves that 2 such runs give equal targets.

| ID | Check |
| --- | --- |
| T1 | `uv run --locked python -m unittest tests.test_robot_table` (`proposed`) |
| T2 | `uv run --locked python -m unittest tests.test_robot_table` (`proposed`) |
| T3 | `uv run --locked python -m unittest tests.test_robot_table` (`proposed`) |
| T4 | `uv run --locked python -m unittest tests.test_action_layout` (`proposed`) |
| T5 | `uv run --locked python -m unittest tests.test_manipulator` (`proposed`) |
| T6 | `uv run --locked python -m unittest tests.test_resolve_indices` (`proposed`) |
| T7 | `uv run --locked python -m unittest tests.test_action_layout` (`proposed`) |
| T8 | `uv run --locked python -m unittest tests.test_resolve_indices` (`proposed`) |
| T9 | `uv run --locked python -m unittest tests.test_gripper` (`proposed`) |
| T10 | `uv run --locked python -m unittest tests.test_gripper` (`proposed`) |
| T11 | `uv run --locked python -m unittest tests.test_no_fixed_robot_names` (`proposed`) |
| T12 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets` (`proposed`) |
| T13 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check lerobot` (`proposed`) |
| T14 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check state` (`proposed`) |
| T15 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check timing` (`proposed`) |
| T16 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check test-robot-timing` (`proposed`) |

These rules define the checks:

- `tests.test_resolve_indices` uses a test robot with 2 manipulators of 7 arm joints each. Its 1 articulation lists the joints as left 1, right 1, left 2, right 2, and so on.
- `tests.test_gripper` builds the YAM gripper and its mirror, with `open_m` 0.0475 and `closed_m` 0.0. It checks that each method gives the mirrored result.
- `tests.test_no_fixed_robot_names` parses each tracked Python file under `simscale/` and `scripts/` with `ast`. It skips `simscale/robot/yam/` and `scripts/run_yam_hardware.py`. It fails on 2 kinds of node. The first kind is a string constant that equals a name in the YAM joint, body, articulation, or prim root tables. The second kind is a subscript with an integer constant or a constant slice. Its target is a name or attribute called `joint_pos`, `joint_pos_target`, `joint_pos_limits`, `body_pos_w`, `action`, or `actions`.
- The golden file is `scripts/checks/data/yam_baseline.npz`. Work item 001.1 writes it from `origin/main` at `d1d1146`. The code that it runs is the same as at `2daf695`, because `d1d1146` changes only `prd.md`.
- `--check targets` replays each of the 3 action sequences in `simscale/evaluation/programs/data/pot_000000.npz`, open loop. At each control step, it reads `joint_pos_target` of each YAM joint. It fails when any value differs from the golden file. The tolerance is 0 rad and 0 m.
- `--check lerobot` exports the replay to a LeRobot dataset in a new temporary folder. It fails when a feature name, a feature shape, the fps, or an action value differs from the golden file. The tolerance for action values is 0 rad and 0 m.
- `--check state` fails when a joint state feature differs from the measured position of its joint by more than 0 rad or 0 m. The data shapes section gives the map from a feature to its joint.
- `--check timing` fails unless the env has a physics time step of 0.00833333333333 s and a decimation of 4, read from the YAM robot config.
- `--check test-robot-timing` builds the env config for a copy of the YAM spec with `physics_dt_s` 0.001 and `decimation` 25. It fails unless the config has 0.001 s and 25.
- Each run of the script prints the Isaac Sim version and the GPU model. It passes its exit status to `SimulationApp.close`.

## Work items

The estimates count added plus deleted lines of code. Each estimate comes from `git diff --shortstat` between neighbouring stack branches, changed as the item text says. Each estimate is an `estimate`.

### Work item 001.1 YAM baseline check

Branch: `task/001.1-yam-baseline-check`

Estimate: 220

Files:

- `scripts/checks/check_yam_baseline.py`
- `scripts/checks/data/yam_baseline.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.1.1 | At the head of this work item, `--check targets`, `--check lerobot`, `--check state`, and `--check timing` pass against the golden file. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |
| 001.1.2 | 2 runs of the replay give equal joint targets at each control step. The tolerance is 0 rad and 0 m. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check repeat` |

When 001.1.2 fails, stop the task. Change this design before any later work item.

### Work item 001.2 Gripper direction

Branch: `task/001.2-gripper-direction`

Estimate: 230. `GripperSpec` about 50, its parse about 30, the 4 sign sites about 60, and the test about 90.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/configs/robot/yam.yaml`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/hang_mug_on_tree_manager.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager.py`
- `simscale/envs/mimic/put_charger_in_drawer_mimic_env.py`
- `tests/test_gripper.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.2.1 | T9 and T10 pass. | `uv run --locked python -m unittest tests.test_gripper` |
| 001.2.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.3 Manipulator table records

Branch: `task/001.3-manipulator-table`

Estimate: 240. The records about 90, the parse about 60, the YAML table about 40, and the tests about 50. The existing arm pose and finger accessors of `RobotSpec` read the new records, so each record has a user outside the tests.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/configs/robot/yam.yaml`
- `tests/test_robot_table.py`
- `tests/test_manipulator.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.3.1 | T1, T2, and T3 pass. | `uv run --locked python -m unittest tests.test_robot_table` |
| 001.3.2 | T5 passes. | `uv run --locked python -m unittest tests.test_manipulator` |
| 001.3.3 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.4 YAM articulations from the table

Branch: `task/001.4-registry-builder`

Estimate: 185, from `stack/05`.

Files:

- `simscale/robot/registry.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `simscale/envs/yam_bimanual_scene.py`
- `simscale/configs/tasks/hang_mug_on_tree.yaml`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.4.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.5 Runtime arms by name

Branch: `task/001.5-runtime-arms`

Estimate: 240, from `stack/07` (204) plus `resolve_indices` for all manipulators and its test.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/robot.py`
- `simscale/utils/grasp.py`
- `tests/test_resolve_indices.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.5.1 | T6 and T8 pass. | `uv run --locked python -m unittest tests.test_resolve_indices` |
| 001.5.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.6 Sysid on table arms

Branch: `task/001.6-sysid-table`

Estimate: 267, from `stack/06`. It is above 250 because 217 of its lines delete the old sysid arm code. `AGENTS.md` asks to delete code that the change makes unused in the same change.

Files:

- `scripts/fit_sim_gains_isaaclab.py`
- `scripts/replay_data.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/robot/spec.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `simscale/sysid/isaaclab.py`
- `simscale/sysid/task_settings.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.6.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |
| 001.6.2 | The unit tests pass. | `uv run --locked python -m unittest discover -s tests` |

### Work item 001.7 Sysid arm width from the table

Branch: `task/001.7-sysid-width`

Estimate: 80. It replaces the fixed width of 6 at `simscale/sysid/isaaclab.py:55`, `simscale/sysid/numerics.py:46`, and `scripts/fit_sim_gains_isaaclab.py:85`.

Files:

- `simscale/sysid/isaaclab.py`
- `simscale/sysid/numerics.py`
- `scripts/fit_sim_gains_isaaclab.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.7.1 | The unit tests pass. | `uv run --locked python -m unittest discover -s tests` |

### Work item 001.8 Action and observation terms from the table

Branch: `task/001.8-configure-robot`

Estimate: 171, from `stack/08`.

Files:

- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/yam_bimanual_env_cfg.py`
- `simscale/utils/perception.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.8.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.9 Robot events and robot timing

Branch: `task/001.9-robot-events-timing`

Estimate: 245, from `stack/09` (158) and `stack/10` (95), less the sysid lines that 001.6 already moved, plus the sysid time step fix.

Files:

- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/yam_bimanual_env_cfg.py`
- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/configs/defaults.yaml`
- `simscale/configs/robot/yam.yaml`
- `simscale/configs/schema.py`
- `simscale/configs/tasks/hang_mug_on_tree.yaml`
- `simscale/sysid/task_settings.py`
- `tests/test_mimic_prebuilt_config.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.9.1 | T15 and T16 pass. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check timing --check test-robot-timing` |
| 001.9.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state` |

### Work item 001.10 Env step through the action layout

Branch: `task/001.10-env-step-layout`

Estimate: 200, from `stack/11` (134) plus `ActionLayout` and its test.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `tests/test_action_layout.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.10.1 | T4 and T7 pass. | `uv run --locked python -m unittest tests.test_action_layout` |
| 001.10.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.11 Task managers and Mimic end effectors

Branch: `task/001.11-mimic-eef`

Estimate: 180, from `stack/12` and `stack/13` without the sign lines that 001.2 moved. It reads the tree lift joint of `hang_mug_on_tree_mimic_env.py:321` from the task config. It does not use the fixed index of `stack/13`.

Files:

- `simscale/envs/tasks/hang_mug_on_tree_manager.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager.py`
- `simscale/evaluation/overlays.py`
- `simscale/envs/mimic/hang_mug_on_tree_mimic_env.py`
- `simscale/envs/mimic/put_charger_in_drawer_mimic_env.py`
- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env.py`
- `simscale/configs/tasks/hang_mug_on_tree.yaml`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.11.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.12 Mimic batched IK

Branch: `task/001.12-mimic-batched-ik`

Estimate: 108, from `stack/14`.

Files:

- `simscale/envs/mimic/yam_mimic_env.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.12.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.13 Mimic single-env IK and Mimic patches

Branch: `task/001.13-mimic-single-ik`

Estimate: 242, from `stack/15` (200) and `stack/36` (42).

Files:

- `simscale/envs/mimic/yam_mimic_env.py`
- `simscale/utils/mimic_patches.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.13.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.14 Teleop RPC through the layout

Branch: `task/001.14-teleop-rpc-layout`

Estimate: 181, from `stack/16`.

Files:

- `scripts/launch_follower.py`
- `simscale/teleoperation/portal_server.py`
- `simscale/teleoperation/teleop_server.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.14.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.15 Viewports, replay, and recorders by the table

Branch: `task/001.15-replay-recorders`

Estimate: 242, from `stack/17` (110) and `stack/19` (66), plus the prim roots in `simscale/domain_randomization/events.py:743` (about 30) and its test lines.

Files:

- `scripts/launch_follower.py`
- `simscale/utils/perception.py`
- `scripts/mimic/annotate_demos.py`
- `scripts/replay_data.py`
- `simscale/utils/replay.py`
- `simscale/domain_randomization/events.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.15.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.16 LeRobot layout from the table

Branch: `task/001.16-lerobot-layout`

Estimate: 210, from `stack/20` (193) plus the `ActionLayout` name and segment methods.

Files:

- `scripts/replay_data.py`
- `simscale/envs/manipulation_env.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/utils/recorders.py`
- `simscale/robot/manipulator.py`
- `tests/test_action_layout.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.16.1 | T13 and T14 pass. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check lerobot --check state` |
| 001.16.2 | T4 and T7 pass. | `uv run --locked python -m unittest tests.test_action_layout` |

### Work item 001.17 Policy programs by the layout, and delete `YamActionLayout`

Branch: `task/001.17-policy-layout`

Estimate: 245. The YAM parts of `stack/61` are about 150, and `stack/18` is 95. The OpenArm lines of `stack/61` stay out.

Files:

- `simscale/evaluation/programs/scripted_policy.py`
- `simscale/evaluation/yam_policy_wrapper.py`
- `scripts/eval/benchmark_eval_throughput.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/action.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.17.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.18 Drop the per-side robot keys

Branch: `task/001.18-drop-side-keys`

Estimate: 283, from `stack/21`. It is above 250 because 242 of its lines delete accessors and YAML keys that the earlier items made unused.

Files:

- `simscale/configs/robot/yam.yaml`
- `simscale/configs/tasks/put_charger_in_drawer.yaml`
- `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager_cfg.py`
- `simscale/robot/spec.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.18.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

### Work item 001.19 Remaining YAM names, and the name check

Branch: `task/001.19-no-fixed-names`

Estimate: 200. The sites that no stack branch fixes are about 110, and the test is about 90.

Files:

- `simscale/robot/bimanual_robot.py`
- `simscale/envs/mimic/hang_mug_on_tree_mimic_env_cfg.py`
- `simscale/envs/mimic/put_charger_in_drawer_mimic_env_cfg.py`
- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`
- `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.19.1 | T11 passes. | `uv run --locked python -m unittest tests.test_no_fixed_robot_names` |
| 001.19.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check targets --check lerobot --check state --check timing` |

## Child tasks

none
