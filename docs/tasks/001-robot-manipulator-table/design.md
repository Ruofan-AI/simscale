# 001 Robot manipulator table: design

Reviewed against: `docs/tasks/001-robot-manipulator-table/prd.md` b25492b9316b1f86f599acf5d8ace334689fd938

## Answer

Parse a manipulator table from `simscale/configs/robot/yam.yaml` into frozen records, and resolve names to PhysX indices once at startup. Generic code then reads only the records and the indices. The task has 22 work items that merge in number order. Work items 001.1 and 001.2 record the YAM baseline before any other change. Each later work item runs the baseline check.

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

A `Manipulator` also rejects a joint name that it repeats. `RobotSpec` rejects 2 manipulators with the same side. It also rejects an arm joint that has no controller gains, and the error names each such joint of each manipulator.

`GripperSpec` gives these methods. Each caller passes its inputs and uses the result with no arithmetic of its own on positions.

- `closure(position_m)` is 0 at open and 1 at closed. `position_m(closure)` is its inverse.
- `closing_sign` is +1 when `closed_m > open_m`, otherwise -1.
- `is_closer(a_m, b_m)` is true when `a_m` is more closed than `b_m`.
- `clamp_grasp_command(command_m, measured_m, extra_m)` limits a command to `extra_m` beyond the measured position, toward closed, and never past `closed_m`.
- `is_opening(previous_m, command_m, delta_m)` is true when the command moves at least `delta_m` toward open.

`resolve_indices(manipulators, articulations)` takes all manipulators of the robot and, for each articulation name, its joint names and body names. It raises one `ValueError` that names each missing name of each manipulator. `simscale/robot/robot.py` calls it once at startup with every articulation of the scene.

The YAM names in data files keep their current values:

- The HDF5 observation keys are `<manipulator name>_joint_pos` and `<side>_gripper_state`, such as `left_arm_joint_pos` and `left_gripper_state`.
- The LeRobot feature names are `<side>_joint<n>.pos` for arm joint `n`, counted from 1 in table order. The gripper feature is `<side>_finger.pos`.
- `<side>_finger.pos` holds the position of the command joint of that side's gripper. This is the meaning of "the joint that its name gives" in T14. For YAM, the command joint is `left_finger` on both arms, as at `2daf695`.

## Designs compared

| Design | Cost | Label |
| --- | --- | --- |
| A. A manipulator table in the robot config, parsed into frozen records. Generic code reads records and indices that are resolved once at startup. | About 4,200 changed lines in 22 work items, from the work item estimates below. Each new robot adds 1 YAML table and 1 builder. | `estimate` |
| B. Keep positional constants, but move them into 1 layout class for each robot, such as `YamActionLayout` and `OpenArmActionLayout`. | Each of the about 70 inventory sites still needs the right class. Each new robot adds a class and a branch at each site that differs. A missing branch reads the wrong joint with no error. | `inferred` from the inventory |
| C. Use Isaac Lab `SceneEntityCfg` joint and body name patterns at each site, with no table. | Each site repeats the YAM names, so a new robot edits each site. Isaac Lab has no record for the action layout or the gripper direction, so R2 and R4 need their own code anyway. | `inferred` from the inventory |

The inventory lists each site that indexes a joint, body, or action vector at a fixed position. It also lists each site that names a YAM joint, body, or articulation. It was made with `git grep` on `origin/main` at `d1d1146`. It has about 70 sites in 25 files under `simscale/` and `scripts/`.

## Chosen design and why

Design A is the only one where a new robot edits no Python file outside its robot package. That is T11. In A, each joint and body name has one owner, the table, and each index has one place that makes it, `resolve_indices`. A wrong name fails at startup, as R5 asks. B and C keep the YAM facts at each site, so a new robot still edits generic code.

The stack branches `stack/03` to `stack/21` on `origin` hold a first version of design A. The work items reuse that code with these changes:

- The records use units in their field names and a `Side` enum, as `AGENTS.md` asks.
- `ActionLayout` is a frozen dataclass.
- `resolve_indices` covers all articulations in one call and reports the missing names of all manipulators. This is T8.
- Each new type and method arrives in the first work item that uses it outside a test.
- Each work item deletes the accessors and YAML keys that it makes unused.
- `SimulationSpec` drops `use_newton_actuators`, `enhanced_determinism`, and `device`. Only OpenArm needs them, and OpenArm is out of scope.
- Work item 001.12 moves the sysid time step with the robot timing. At `stack/10-robot-timing:simscale/sysid/task_settings.py:51`, sysid still reads `settings["dt"]`, which that branch removes. This is `verified` by `git show` on that line.
- The task fixes the sites that the stack does not fix before `stack/76`. Examples are `simscale/robot/bimanual_robot.py:26`, `simscale/sysid/numerics.py:46`, and the eef keys in the 3 Mimic env configs.
- The tree lift joint of `simscale/envs/mimic/hang_mug_on_tree_mimic_env.py:321` comes from the task config. `stack/13` uses a fixed index there.

## Module boundaries

| Module | Owns | Parses external data |
| --- | --- | --- |
| `simscale/configs/robot/yam.yaml` | The YAM articulation table, manipulator table, controller gains, and simulation timing. | No |
| `simscale/configs/tasks/*.yaml` | Task settings. A task file may name YAM joints and articulations, because it is a YAM task config. | No |
| `simscale/robot/manipulator.py` | The records, `resolve_indices`, `ActionLayout`. It imports no Isaac Lab module. | No |
| `simscale/robot/spec.py` | `RobotSpec`. It reads the robot YAML and builds the records. | Yes. This is the only parser of the robot YAML. |
| `simscale/robot/registry.py` | The map from a robot name to its articulation builder. | No |
| `simscale/robot/yam/` | The YAM articulation builder and YAM asset files. In Python, YAM names appear only here. | No |
| `simscale/robot/robot.py` | The runtime arms. It calls `resolve_indices` once at startup. | No |
| Other Python files under `simscale/` and `scripts/` | Read records from `RobotSpec`, indices from the runtime arms, and names from the configs. | No |
| `scripts/checks/check_yam_baseline.py` | The Isaac Sim checks for T12 to T16, and the YAM baseline. | Yes. It reads the action file and the golden file. |

`packages/joylo`, `packages/robot_control`, and `scripts/run_yam_hardware.py` are out of scope, as `prd.md` says. T11 does not check them.

## Checks

Each command runs from the repo root. The unit test commands use `discover`, because a locked dependency installs a `tests` package that hides the repo's `tests` folder. This is `verified`: `python -m unittest tests.test_table_config` fails at `7fbb341`, and `python -m unittest discover -s tests -p test_table_config.py` passes. Each test and check is `proposed` until its work item adds it.

| ID | Check |
| --- | --- |
| T1 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T2 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T3 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T4 | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| T5 | `uv run --locked python -m unittest discover -s tests -p test_manipulator.py` |
| T6 | `uv run --locked python -m unittest discover -s tests -p test_resolve_indices.py` |
| T7 | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| T8 | `uv run --locked python -m unittest discover -s tests -p test_resolve_indices.py` |
| T9 | `uv run --locked python -m unittest discover -s tests -p test_gripper.py` |
| T10 | `uv run --locked python -m unittest discover -s tests -p test_gripper.py` |
| T11 | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| T12 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay` |
| T13 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check lerobot` |
| T14 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check state` |
| T15 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check timing` |
| T16 | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check test-robot-timing` |

These rules define the unit tests:

- `test_resolve_indices.py` uses a test robot with 2 manipulators of 7 arm joints each. Its 1 articulation lists the joints as left 1, right 1, left 2, right 2, and so on. A second case uses the 2 YAM articulations and a missing name in each one.
- `test_gripper.py` builds the YAM gripper, with `open_m` -0.0475 and `closed_m` 0.0, and its mirror, with `open_m` 0.0475 and `closed_m` 0.0. It checks that each method gives the mirrored result for mirrored inputs.
- `test_no_fixed_robot_names.py` parses each tracked Python file under `simscale/` and `scripts/` with `ast`. It skips `simscale/robot/yam/` and `scripts/run_yam_hardware.py`. It fails on each of these nodes:
  - A string constant, a docstring, or a part of an f-string that holds a YAM joint, body, articulation, or prim root name. A name counts when no letter or digit comes right before or after it.
  - A subscript with an integer constant or a constant slice, when the source text of its value holds `joint_`, `body_`, `action`, `eef`, or `jacobian`.
  - An integer constant 6, 7, 12, 13, or 14 in one of 4 places. These are a subscript, a tuple compared with `.shape`, a keyword argument `num_dofs`, and an argument of `zeros`, `empty`, `ones`, `full`, `randn`, `rand`, `reshape`, `view`, or `range`.
  - A dict whose keys are `"start"` and `"end"` and whose values are integer constants.

These rules define the Isaac Sim check `scripts/checks/check_yam_baseline.py`:

- PhysX runs on the CPU device, so that 2 runs give equal results. A GPU that the locked Isaac Sim version supports renders the cameras with the `isaac_rtx` renderer. The grasp clamp is on.
- Each run prints the Isaac Sim version and the GPU model. It passes its exit status to `SimulationApp.close`.
- The golden file is `scripts/checks/data/yam_baseline.npz`. Work items 001.1 and 001.2 write it at their heads. Their code is the same as at `2daf695`, because `d1d1146` changes only `prd.md`.
- `--check replay` replays each of the 3 action sequences in `simscale/evaluation/programs/data/pot_000000.npz`, open loop. It records to HDF5 in a new temporary folder. It fails when a joint target at a control step differs from the golden file by more than 0 rad or 0 m. It also fails when an HDF5 observation key or value differs from the golden file. It also fails when a camera renders no frame in a step.
- `--check lerobot` exports the replay to a LeRobot dataset in a new temporary folder. It fails when a feature name, a feature shape, the fps, or an action value differs from the golden file. The tolerance for action values is 0 rad and 0 m.
- `--check state` fails when a joint state feature differs from the measured position of its joint by more than 0 rad or 0 m. The data shapes section gives the map from a feature to its joint.
- `--check timing` fails unless the env has a physics time step of 0.00833333333333 s and a decimation of 4. From work item 001.12, it also fails unless these values come from `RobotSpec.simulation`.
- `--check test-robot-timing` makes the env for a copy of the YAM spec with `physics_dt_s` 0.001 and `decimation` 25. It steps the env 1 control step. It fails unless the running env has a physics time step of 0.001 s and a decimation of 25.
- `--check repeat` runs `--check replay` twice. It fails when any joint target or HDF5 value differs between the runs.
- `--check sysid` runs the sysid rollout of `simscale/sysid/isaaclab.py` for each YAM arm with the gains of `yam.yaml` and a fixed excitation. It fails when a joint trajectory differs from the golden file by more than 0 rad.
- `--check viewports` runs without `--headless`. It opens the camera viewports as `scripts/launch_follower.py` does. It fails unless each viewport renders at least 1 frame in each step.

The baseline check is this command. Each work item from 001.3 on runs it, as its last criterion:

`uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid`

## Work items

The estimates count added plus deleted lines of code. Each estimate comes from `git diff --numstat` between neighbouring stack branches, changed as the item text says. Each estimate is an `estimate`.

### Work item 001.1 YAM replay baseline

Branch: `task/001.1-yam-replay-baseline`

Estimate: 240

Files:

- `scripts/checks/check_yam_baseline.py`
- `scripts/checks/data/yam_baseline.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.1.1 | 2 replays give equal joint targets and HDF5 values. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check repeat` |
| 001.1.2 | The replay, LeRobot, state, and timing checks pass against the golden file. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing` |

When 001.1.1 fails, stop the task. Change this design before any later work item.

### Work item 001.2 Sysid and viewport baseline

Branch: `task/001.2-sysid-viewport-baseline`

Estimate: 150

Files:

- `scripts/checks/check_yam_baseline.py`
- `scripts/checks/data/yam_baseline.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.2.1 | The sysid check passes against the golden file. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check sysid` |
| 001.2.2 | Each viewport renders at least 1 frame in each step. | `uv run --locked python scripts/checks/check_yam_baseline.py --check viewports` |

### Work item 001.3 Gripper direction

Branch: `task/001.3-gripper-direction`

Estimate: 240. `GripperSpec` about 60, its parse about 30, the 4 sign sites about 60, and the test about 90.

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
| 001.3.1 | T9 and T10 pass. | `uv run --locked python -m unittest discover -s tests -p test_gripper.py` |
| 001.3.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.4 Manipulator table records

Branch: `task/001.4-manipulator-table`

Estimate: 245. The records about 90, the parse about 60, the YAML table about 40, and the tests about 55. The existing arm pose and finger accessors of `RobotSpec` read the new records, so each record has a user outside the tests.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/configs/robot/yam.yaml`
- `tests/test_robot_table.py`
- `tests/test_manipulator.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.4.1 | T1, T2, and T3 pass. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| 001.4.2 | T5 passes. | `uv run --locked python -m unittest discover -s tests -p test_manipulator.py` |
| 001.4.3 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.5 YAM articulations from the table

Branch: `task/001.5-registry-builder`

Estimate: 205, from `stack/05` (185) plus the gains check of `RobotSpec`.

Files:

- `simscale/robot/registry.py`
- `simscale/robot/spec.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `simscale/envs/yam_bimanual_scene.py`
- `simscale/configs/robot/yam.yaml`
- `simscale/configs/tasks/hang_mug_on_tree.yaml`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.5.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.6 Runtime arms by name

Branch: `task/001.6-runtime-arms`

Estimate: 235. The `robot.py` part of `stack/07` is 124. `ManipulatorIndices` and `resolve_indices` for all articulations are about 45, and the test is about 65.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/robot.py`
- `tests/test_resolve_indices.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.6.1 | T6 and T8 pass. | `uv run --locked python -m unittest discover -s tests -p test_resolve_indices.py` |
| 001.6.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.7 Grasp checks by runtime arm

Branch: `task/001.7-grasp-runtime-arm`

Estimate: 80, the `grasp.py` part of `stack/07`.

Files:

- `simscale/utils/grasp.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.7.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.8 Sysid on table arms

Branch: `task/001.8-sysid-table`

Estimate: 267, from `stack/06`. It is above 250 because 217 of its lines delete the old sysid arm code. `AGENTS.md` asks to delete code that the change makes unused in the same change.

Files:

- `scripts/fit_sim_gains_isaaclab.py`
- `scripts/replay_data.py`
- `simscale/configs/robot/yam.yaml`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/robot/spec.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `simscale/sysid/isaaclab.py`
- `simscale/sysid/task_settings.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.8.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.9 Sysid arm width from the table

Branch: `task/001.9-sysid-width`

Estimate: 80. It replaces the fixed width of 6 at `simscale/sysid/isaaclab.py:55`, `simscale/sysid/numerics.py:46`, and `scripts/fit_sim_gains_isaaclab.py:85`.

Files:

- `simscale/sysid/isaaclab.py`
- `simscale/sysid/numerics.py`
- `scripts/fit_sim_gains_isaaclab.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.9.1 | The baseline check passes. Its sysid check runs the changed code. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.10 Action and observation terms from the table

Branch: `task/001.10-configure-robot`

Estimate: 171, from `stack/08`.

Files:

- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/yam_bimanual_env_cfg.py`
- `simscale/utils/perception.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.10.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.11 Robot events from the table

Branch: `task/001.11-robot-events`

Estimate: 158, from `stack/09`.

Files:

- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/yam_bimanual_env_cfg.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.11.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.12 Robot timing

Branch: `task/001.12-robot-timing`

Estimate: 160. `stack/10` is 95, the sysid time step fix is about 10, and the 2 timing check changes are about 55.

Files:

- `scripts/checks/check_yam_baseline.py`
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
| 001.12.1 | T15 and T16 pass. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check timing --check test-robot-timing` |
| 001.12.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.13 Env step through the action layout

Branch: `task/001.13-env-step-layout`

Estimate: 210, from `stack/11` (134) plus `ActionLayout`, `set_mirror_targets`, and the test.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/robot.py`
- `simscale/robot/spec.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `tests/test_action_layout.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.13.1 | T4 and T7 pass. | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| 001.13.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.14 Task managers and Mimic end effectors

Branch: `task/001.14-mimic-eef`

Estimate: 180, from `stack/12` and `stack/13` without the sign lines that 001.3 moved.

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
| 001.14.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.15 Mimic batched IK

Branch: `task/001.15-mimic-batched-ik`

Estimate: 108, from `stack/14`.

Files:

- `simscale/envs/mimic/yam_mimic_env.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.15.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.16 Mimic single-env IK and Mimic patches

Branch: `task/001.16-mimic-single-ik`

Estimate: 242, from `stack/15` (200) and `stack/36` (42).

Files:

- `simscale/envs/mimic/yam_mimic_env.py`
- `simscale/utils/mimic_patches.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.16.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.17 Teleop RPC through the layout

Branch: `task/001.17-teleop-rpc-layout`

Estimate: 181, from `stack/16`.

Files:

- `scripts/launch_follower.py`
- `simscale/teleoperation/portal_server.py`
- `simscale/teleoperation/teleop_server.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.17.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.18 Viewports, replay, and prim roots by the table

Branch: `task/001.18-viewports-replay`

Estimate: 206, from `stack/17` (110) and `stack/19` (66), plus the prim roots in `simscale/domain_randomization/events.py:743` (about 30).

Files:

- `scripts/launch_follower.py`
- `simscale/utils/perception.py`
- `scripts/mimic/annotate_demos.py`
- `scripts/replay_data.py`
- `simscale/utils/replay.py`
- `simscale/domain_randomization/events.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.18.1 | Each viewport renders at least 1 frame in each step. | `uv run --locked python scripts/checks/check_yam_baseline.py --check viewports` |
| 001.18.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.19 LeRobot layout from the table

Branch: `task/001.19-lerobot-layout`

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
| 001.19.1 | T4 and T7 pass. | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| 001.19.2 | The baseline check passes. It includes T13 and T14. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.20 Policy programs by the layout, and delete `YamActionLayout`

Branch: `task/001.20-policy-layout`

Estimate: 245. The YAM parts of `stack/61` are about 150, and `stack/18` is 95. The OpenArm lines of `stack/61` stay out.

Files:

- `simscale/evaluation/programs/scripted_policy.py`
- `simscale/evaluation/yam_policy_wrapper.py`
- `scripts/eval/benchmark_eval_throughput.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/action.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.20.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.21 Drop the remaining per-side robot keys

Branch: `task/001.21-drop-side-keys`

Estimate: 150. `stack/21` is 283, but the earlier work items delete the accessors and keys that they make unused. This item deletes only what remains.

Files:

- `simscale/configs/robot/yam.yaml`
- `simscale/configs/tasks/put_charger_in_drawer.yaml`
- `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager_cfg.py`
- `simscale/robot/spec.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.21.1 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

### Work item 001.22 Remaining YAM names, and the name check

Branch: `task/001.22-no-fixed-names`

Estimate: 230. The sites that no stack branch fixes are about 110, and the test is about 120.

Files:

- `simscale/robot/bimanual_robot.py`
- `simscale/envs/mimic/hang_mug_on_tree_mimic_env_cfg.py`
- `simscale/envs/mimic/put_charger_in_drawer_mimic_env_cfg.py`
- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`
- `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager.py`
- `simscale/utils/physics_events.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.22.1 | T11 passes. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.22.2 | The baseline check passes. | `uv run --locked python scripts/checks/check_yam_baseline.py --headless --check replay --check lerobot --check state --check timing --check sysid` |

## Child tasks

none
