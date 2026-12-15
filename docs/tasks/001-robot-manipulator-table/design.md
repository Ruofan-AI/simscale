# 001 Robot manipulator table: design

Reviewed against: `docs/tasks/001-robot-manipulator-table/prd.md` 7347d3c0367c9e19893694944174dd14d8371dbc

## Answer

The shared code reads the manipulator table as frozen records and resolves names to PhysX indices once at startup. The 29 work items merge in number order, with the YAM baseline and T11 checks first.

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
| | `path` | `str`, prim path relative to the default prim of the robot USD. Its last segment is the body name. |
| | `keypoints_m` | 3 points of `tuple[float, float, float]`, metres in the finger frame: the tip, then 2 base points. The tip differs from the midpoint of the base points, because the grasp code divides by that distance. |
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
| | `usd_path` | `str`, the robot USD file, relative to the repo root |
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

A `Manipulator` also rejects a joint name that it repeats. `RobotSpec` rejects 2 manipulators with the same side. So `RobotSpec.manipulator_for(side)` returns exactly 1 manipulator, and the runtime robot gives `arm(side)` in the same way. Work items write `robot.arm(Side.LEFT)` where the stack branches write `robot.left_arm`.

When `RobotSpec` parses the table, it reads the joint and body names of each articulation's USD file with `pxr`. It raises one `ValueError` that names each missing joint or body of each manipulator. The same error names each arm joint and each gripper joint without controller gains or an effort limit. Startup builds `RobotSpec` before any Isaac Lab articulation config, so a wrong name stops startup with this error. This is `inferred` from `origin/stack/05-registry-builder`, where the scene builds each articulation config from the spec. Isaac Lab would otherwise fail first, on 1 articulation. `resolve_matching_names_values({"joint1": 0.0, "joint9": 0.0}, ["joint1", "joint2"])` raises its own `ValueError`, which is `verified`. The YAM effort limits are now in the local `EFFORT` map of `build_yam_articulation`, at `simscale/robot/yam/yam.py:48`. They move to the controller block of `yam.yaml`, so the builder reads only checked values.

`GripperSpec` gives these members. Callers make no direction compare of their own. For YAM, each method uses the same float operations as the code that it replaces, so each YAM result stays bit-equal. For the mirror gripper, each method swaps the operator and the sign.

- `closure(position_m)` is 0 at open and 1 at closed. The "Decision for the human" section says why it has no caller outside its test.
- `opens(previous_m, command_m, margin_m)` is true when the command moves toward open by more than `margin_m`. For YAM, it computes `command_m < previous_m - margin_m`, as at `hang_mug_on_tree_manager.py:189` and `put_charger_in_drawer_manager.py:502`.
- `closes(previous_m, command_m, margin_m)` is true when the command moves toward closed by more than `margin_m`. For YAM, it computes `command_m > previous_m + margin_m`, as at `put_charger_in_drawer_manager.py:503`.
- `opened_by(previous_m, command_m, delta_m)` is true when the command moves toward open by at least `delta_m`. For YAM, it computes `previous_m - command_m >= delta_m`, as at `put_charger_in_drawer_mimic_env.py:482-484` and `:488`.
- `grasp_limit_m(measured_m, extra_m)` is the furthest grasp command toward closed. For YAM, it computes `torch.clamp(measured_m + extra_m, max=closed_m)`, as at `yam_bimanual_env.py:610-613`.
- `past_limit(command_m, limit_m)` is true when the command is beyond the limit toward closed. For YAM, it computes `command_m > limit_m`, as at `yam_bimanual_env.py:616-617` and `:634-639`.

A signed distance compared with a margin is not bit-equal. In float32, with a previous position of -0.02 and a step of 1e-6, `command < previous - 1e-6` gives `False` and `previous - command > 1e-6` gives `True`. This is `verified` with `torch`. So the methods keep the operators of the current code.

`resolve_indices(manipulators, articulations)` takes all manipulators of the robot and, for each articulation name, its PhysX joint names and body names. It returns the `ManipulatorIndices` of each manipulator. It raises one `ValueError` that names each missing name of each manipulator. `simscale/robot/robot.py` calls it once at startup with every articulation of the scene.

The YAM names in data files keep their current values. `simscale/robot/manipulator.py` is the only module that builds them.

- The HDF5 observation keys are `<manipulator name>_joint_pos` and `<side>_gripper_state`, such as `left_arm_joint_pos` and `left_gripper_state`.
- The LeRobot feature names are `<side>_joint<n>.pos` for arm joint `n`, counted from 1 in table order. The gripper feature is `<side>_finger.pos`.
- `<side>_finger.pos` holds the position of the command joint of that side's gripper. This is the meaning of "the joint that its name gives" in T14. For YAM, the command joint is `left_finger` on both arms, as at `2daf695`.
- The LeRobot segment keys are `<side>_arm` and `<side>_gripper`.

## Designs compared

| Design | Cost | Label |
| --- | --- | --- |
| A. A manipulator table in the robot config, parsed into frozen records. Generic code reads records and indices that are resolved once at startup. | About 6,000 changed lines in 29 work items, from the work item estimates below. Each new robot adds 1 YAML table and 1 builder. | `estimate` |
| B. Keep positional constants, but move them into 1 layout class for each robot, such as `YamActionLayout` and `OpenArmActionLayout`. | Each of the 430 sites that the T11 rules find on `origin/main` still needs the right class. Each new robot adds a class and a branch at each site that differs. A missing branch reads the wrong joint with no error. | `inferred` from the T11 prototype run |
| C. Use Isaac Lab `SceneEntityCfg` joint and body name patterns at each site, with no table. | Each site repeats the YAM names, so a new robot edits each site. Isaac Lab has no record for the action layout or the gripper direction, so R2 and R4 need their own code anyway. | `inferred` from the T11 prototype run |

An earlier T11 prototype ran on `origin/main` at `d1d1146`. It found 430 sites in 34 files, and each of those files is in a work item list. This is `verified` by that run. On `origin/stack/21-drop-spec-side-accessors`, it found 159 sites in 29 files. Work item 001.8 extends the prototype with the scope, import, body lookup, and index checks below.

## Chosen design and why

In design A, a developer can add a robot without changing shared code for joint, body, articulation, or action access. R3 in `prd.md` defines the shared code. Only design A meets T11. The choice of a robot by name is out of scope, as `prd.md` says. So the YAM scene imports the YAM articulation builder, and the task adds no robot registry. `AGENTS.md` forbids a factory with 1 user. In A, each joint and body name has one owner, the table, and each index has one place that makes it, `resolve_indices`. A wrong name fails at startup, as R5 asks. B and C keep the YAM facts at each site, so a new robot still edits generic code.

The stack branches `stack/03` to `stack/21` on `origin` hold a first version of design A. The work items reuse that code with these changes:

- The records use units in their field names and a `Side` enum, as `AGENTS.md` asks.
- `ActionLayout` is a frozen dataclass.
- `resolve_indices` covers all articulations in one call and reports the missing names of all manipulators. This is T8.
- Except for `GripperSpec.closure` under T9, each new type and method arrives in the first work item that uses it outside a test. For example, `eef_pose_w` and `measured_action` arrive in 001.20 with their first callers, not with the runtime arms in 001.12.
- Each work item deletes the accessors and YAML keys that it makes unused.
- `SimulationSpec` drops `use_newton_actuators`, `enhanced_determinism`, and `device`. Only OpenArm needs them, and OpenArm is out of scope.
- Work item 001.18 moves the sysid time step with the robot timing. At `stack/10-robot-timing:simscale/sysid/task_settings.py:50`, sysid still reads `settings["dt"]`, which that branch removes. This is `verified` by `git show` on that line.
- The task fixes the sites that the stack does not fix before `stack/76`. Examples are `simscale/robot/bimanual_robot.py:26`, `simscale/sysid/numerics.py:46`, and the eef keys in the 3 Mimic env configs.
- The tree lift joint of `simscale/envs/mimic/hang_mug_on_tree_mimic_env.py:321` comes from the task config. `stack/13` uses a fixed index there.
- At `stack/15-mimic-single-ik:simscale/envs/mimic/yam_mimic_env.py:47`, the code adds the PhysX floating-base offset of 6 to each joint id. The work item names it `PHYSX_BASE_DOF`, because it is a PhysX fact and not a YAM fact.

## Decision for the human

T9 asks that closure is 0 at open and 1 at closed. Only `tests/test_robot_table.py` calls `closure` in the stack. The OpenArm scripts call `position`. This is `verified` with `git grep -nE '\.closure\(|\.position\(' origin/stack/76-sysid-robot-timing`. So `GripperSpec.closure` has only its test as a user. That conflicts with "Add no code that nothing uses or that never runs" in `AGENTS.md`. This design keeps `closure` so that T9 can pass. The merge of this PR is the human's confirmation of that choice. The other choice is to remove T9 in a change to `prd.md`.

## Module boundaries

| Module | Owns | Parses external data |
| --- | --- | --- |
| `simscale/configs/robot/yam.yaml` | The YAM articulation table, manipulator table, controller gains, effort limits, and simulation timing. | No |
| `simscale/configs/tasks/*.yaml` | Task settings. A task file may name YAM joints and articulations, because it is a YAM task config. | No |
| `simscale/robot/manipulator.py` | The records, `resolve_indices`, `ActionLayout`, and the data-file key formats. It imports no Isaac Lab module. | No |
| `simscale/robot/spec.py` | `RobotSpec`. It reads the robot YAML and builds the records. It checks the table names against the robot USD. | Yes. This is the only parser of the robot YAML. |
| `simscale/robot/yam/` | The YAM articulation builder and YAM asset files. | No |
| `simscale/robot/robot.py` | The runtime arms. It calls `resolve_indices` once at startup. | No |
| Other shared modules outside `scripts/checks/` | Read records from `RobotSpec`, indices from the runtime arms, and names from the configs. | No |
| `scripts/checks/check_yam_*.py` | The YAM checks. They can use YAM names and fixed positions to check the table against the baseline. | Yes. Each reads its inputs and any golden files. |
| `scripts/checks/check_common.py` | Shared checks of input arrays, layer units, and recorded values. | Yes. It reads the replay program and recorded files. |
| `scripts/checks/run_yam_baseline.py` | Runs the YAM checks by filename in separate processes. | Yes. It reads command-line options. |
| `scripts/checks/check_robot_timing.py` | Checks the timing of YAM and a test robot through the shared code. | No |

`packages/joylo`, `packages/robot_control`, and `scripts/run_yam_hardware.py` are out of scope, as `prd.md` says. T11 does not check them.

## Checks

Each command runs from the repo root. The unit test commands use `discover`, because the locked dependency `draccus` installs a `tests` package that hides the repo's `tests` folder. This is `verified`: `python -m unittest tests.test_table_config` fails at `7fbb341`, and `python -m unittest discover -s tests -p test_table_config.py` passes. Each test and check is `proposed` until its work item adds it.

| ID | Check |
| --- | --- |
| T1 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T2 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T3 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T4 | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| T5 | `uv run --locked python -m unittest discover -s tests -p test_manipulator.py` |
| T6 | `uv run --locked python -m unittest discover -s tests -p test_resolve_indices.py` |
| T7 | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| T8 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T9 | `uv run --locked python -m unittest discover -s tests -p test_gripper.py` |
| T10 | `uv run --locked python -m unittest discover -s tests -p test_gripper.py` |
| T11 | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| T12 | `uv run --locked python scripts/checks/check_yam_replay.py --headless` |
| T13 | `uv run --locked python scripts/checks/check_yam_lerobot.py --headless` |
| T14 | `uv run --locked python scripts/checks/check_yam_lerobot.py --headless` |
| T15 | `uv run --locked python scripts/checks/check_robot_timing.py --headless` |
| T16 | `uv run --locked python scripts/checks/check_robot_timing.py --headless` |

### Unit tests

- `test_check_common.py` checks replay inputs, layer units, exact array comparisons, and the commands that the baseline runner selects.
- `test_resolve_indices.py` uses a test robot with 2 manipulators of 7 arm joints each. Its 1 articulation lists the joints as left 1, right 1, left 2, right 2, and so on. A second case uses the 2 YAM articulations and a missing name in each one.
- For T8, `test_robot_table.py` parses a YAM table with a wrong joint name on the left and a wrong body name on the right. The wrong joint has no gains. It checks that 1 `ValueError` names both names and the joint without gains. It reads `simscale/robot/yam/arm/yam.usd`.
- `test_gripper.py` builds the YAM gripper, with `open_m` -0.0475 and `closed_m` 0.0, and its mirror, with `open_m` 0.0475 and `closed_m` 0.0. For mirrored inputs, it checks that `grasp_limit_m` gives mirrored positions. It checks that `closure`, `past_limit`, `opens`, `closes`, and `opened_by` give equal results.
- `test_gripper.py` also parses `simscale/envs/tasks/yam_bimanual_env.py`, `simscale/envs/tasks/hang_mug_on_tree_manager.py`, `simscale/envs/tasks/put_charger_in_drawer_manager.py`, and `simscale/envs/mimic/put_charger_in_drawer_mimic_env.py`. It fails on each `<`, `>`, `<=`, or `>=` compare with an operand whose source text holds `_command` or `gripper_idx`. On `origin/main`, this finds the 9 direction compares that the methods above replace, and no other compare. This is `verified` with `ast` on those files. So each grasp check and each gripper command of T10 goes through a method that the test checks with mirrored inputs.

### The T11 test

`test_no_fixed_robot_names.py` parses each tracked Python file in the shared code with `ast`. It applies the exclusions in R3 before it checks the syntax tree.

- A robot package is `simscale/robot/<robot>/` with a matching `simscale/configs/robot/<robot>.yaml`. The test skips each such package. It still checks shared modules such as `simscale/robot/spec.py`.
- The test skips `scripts/run_yam_hardware.py` and the YAM checks. The YAM check pattern matches only files directly under `scripts/checks/`. The helper, the runner, and `check_robot_timing.py` remain shared.

An `import` or `from` statement that imports a YAM check in shared code always fails the test. This includes files in `PENDING`. The test checks module names before aliasing. It covers bare and qualified names, relative imports, and imports from the parent package. Running a check by filename does not import it. The scan cannot detect every dynamic import. R3 still forbids dynamic imports of YAM checks in shared code.

A boundary below means that no letter or digit is right before or after the text. The test reports a site for each node of these 6 kinds.

1. A name. This is a string constant that holds a YAM name with a boundary. String constants include docstrings and the text parts of f-strings. The YAM names are these:
   - each joint and body name in `simscale/robot/yam/arm/yam.usd`, with a separate rule below for the root body `arm`. These are `joint1` to `joint6`, `rootJoint_arm`, `left_finger`, `right_finger`, `link_1` to `link_6`, `camera_mount`, `camera_frame`, and `camera_d405`.
   - the articulation names `left_arm` and `right_arm`, and the prim roots `LeftArm` and `RightArm`
   - the text `joint[1-6]`, which is a joint name pattern
2. An attribute. This is an attribute access named `left_arm` or `right_arm`, such as `self.robot.right_arm`.
3. A built name. This is a string constant in an f-string or a `+` expression that starts with `_arm` and has a boundary after it. A built name is also a string constant that ends with `joint` or `link_`, before a replacement field of an f-string. An example is `f"joint{i}"`. The same holds before a value that is not a constant in a `+` expression. `simscale/robot/manipulator.py` is exempt from this rule, because it builds the data-file keys.
4. A width. This is an integer constant 6, 7, 12, 13, or 14. These cases are exempt:
   - a constant inside a keyword argument named `num_envs`, `figsize`, or `eef_subtask_constraint_tuple`
   - the upper bound 7 of a slice `3:7`, which selects the quaternion of a 7-value pose
   - a constant in a module-level assignment to a name in `NOT_WIDTHS`. The test holds `NOT_WIDTHS`, the pairs of file and name whose value is not a robot width. They are `PHYSX_BASE_DOF` in `simscale/envs/mimic/yam_mimic_env.py`, the PhysX floating-base offset, and `DAMPING_RETRIES` in `simscale/sysid/numerics.py`, the retry count of the fit.
5. A literal. This is a list or tuple display of exactly 6, 7, 12, 13, or 14 numbers. It is also a subscript whose index is such a tuple, such as `np.r_[80, 80, 80, 40, 10, 10, 5, 5, 5, 1.5, 1.5, 1.5]`.
6. An index. Treat consecutive scalar subscripts such as `actions[0][1]` as `actions[0, 1]` for this check. The following rules apply to indices with two or more items. The source text of the indexed value holds a vector word with a boundary. A local name assigned from such a text counts too. The test reports a constant integer in the last index or either bound of the last slice. A negative integer counts. These cases change the rule:
   - When the value text holds `limits`, the items between the first and the last count in place of the last item. The last item selects the lower or the upper limit.
   - When the value text holds a vector word for bodies, the items between the first and the last count too. They select the body.
   - A value whose text ends in `.shape` is exempt.
   - A last item `:3`, `0:3`, `3:`, or `3:7` splits a 7-value pose into position and quaternion. It is exempt, unless the value text holds a vector word for joints, actions, or sysid.
   - The vector words for joints are `joint_pos`, `joint_vel`, `joint_acc`, `joint_effort`, and `arm_joint`.
   - The vector words for bodies are `body_pos`, `body_quat`, `body_pose`, `body_lin_vel`, `body_ang_vel`, `body_vel`, and `body_state`.
   - The vector words for actions are `action`, `actions`, `processed_actions`, and `state_history`.
   - The vector words for sysid are `q`, `qs`, `q_des`, `qd`, `gains`, `kp`, and `kd`.

Kind 1 counts `"arm"` in a body lookup, such as `robot.body_names.index("arm")` or `robot.find_bodies("arm")`. The test ignores `arm` in prose or a config key such as `spec.get("arm")`. A path such as `arm/link_6` still fails through `link_6`.

Kind 6 also reports a constant index or slice bound on a single action vector, such as `action[0]`. A row selection such as `actions[0]` on a batch is valid. For the static check, `action` denotes one vector and `actions` denotes a batch. An index into that row still counts. The test skips other single indices, such as the row `joint_pos_des[0]` at `simscale/envs/mimic/yam_mimic_env.py:401`. The name alone cannot prove the shape. T11 still forbids fixed columns under other names.

During migration the test holds `PENDING`, the set of files that still have sites. The test fails when a file outside `PENDING` has a site. It also fails when a file in `PENDING` has no site. Work item 001.8 adds the test with the 34 files of the prototype run in `PENDING`. This comparison checks progress only. In 001.29, first change the test to require zero sites and delete `PENDING`. Verify that it fails on the last six files before fixing them. The baseline and T11 then run the same strict test.

The work items section names the item that removes each file. That item clears each remaining site of the file, docstrings included, and its estimate holds those lines. The prototype ran on each stack branch from `stack/03` to `stack/21`. The table gives each file to the item whose stack change clears its last site. A file that no stack change clears goes to an item that changes it for other reasons.

The test finds these 6 kinds of site. It does not prove that no fixed position is left, because other code can hide one. An example is `plt.subplots(2, 3)` at `scripts/fit_sim_gains_isaaclab.py:160`, which makes 1 plot for each of 6 joints. Work item 001.15 changes it. Each work item removes each fixed position that it finds, also outside these kinds.

A work item adds no site to a file outside `PENDING`. For example, `stack/12` writes `self.robot.left_arm` in `simscale/envs/tasks/hang_mug_on_tree_manager.py`, which has no site on `origin/main`. Work item 001.20 writes `self.robot.arm(Side.LEFT)` there.

### The Isaac Sim checks

These rules apply to each Isaac Sim check in `scripts/checks/`:

- Each check runs the code that it covers through the functions and the command-line options that exist at `2daf695`. Its work item chooses the exact options, and the criteria of that item prove them.
- PhysX runs on the CPU device with seed 0. A GPU that the locked Isaac Sim version supports renders the cameras with the `isaac_rtx` renderer.
- The replay, LeRobot, demo, and Mimic generation checks turn the grasp clamp on, so the baseline runs the clamp code. Each other check keeps the clamp setting that its code has at `2daf695`.
- Each check prints the Isaac Sim version and the GPU model. It passes its exit status to `SimulationApp.close`.
- A check copies each simulation value it keeps into memory it owns in the statement that reads the value. For example, a later reset must leave the recorded joint targets of every step unchanged.
- Each check except `check_robot_timing.py` and `check_yam_benchmark.py` compares its outputs with its golden files in `scripts/checks/data/golden/`. The tolerance is 0 for each value.
- Each baseline work item writes its golden files with `--write-golden`. `--write-golden` exits non-zero when `simscale/` or `scripts/` differ from `2daf695` outside `scripts/checks/`. So each golden file records the code of `2daf695`. No later work item lists a golden file, so no later work item can change one.
- A work item that renames or deletes a function that a check calls also changes that check, and lists it. It never changes what the check compares.
- Each golden file is binary, so it counts as zero lines.
- Each check takes `--repeat`, which runs it twice and fails when the 2 runs differ in any value.
- Each check asserts the `metersPerUnit` and the up axis of each layer that its stage uses, except anonymous layers. `check_common.py` holds the expected value of each layer. `gate_horizontal_bar.usd` and `gate_vertical_bar.usd` of the workstation expect 0.01 and Y. Each other layer expects 1.0 and Z. This is `verified` with `UsdGeom.GetStageMetersPerUnit` and `UsdGeom.GetStageUpAxis` on each layer of `yam.usd`, `cooking_pot_000000.usd`, `induction_cooktop_000000.usd`, and `workstation_table_collision.usda`.
- Each check that renders asserts that each camera renders at least 1 frame in each step.

| Check | What it covers | What it compares |
| --- | --- | --- |
| `check_yam_replay.py` | The YAM env, an open-loop replay of each of the 3 action sequences in `simscale/evaluation/programs/data/pot_000000.npz`, and HDF5 recording. The pot and cooktop start at the poses of that file. | Each joint target at each control step. Each dataset in the HDF5 file, with its key, shape, dtype, and values. The physics time step 0.00833333333333 s and the decimation 4. |
| `check_yam_lerobot.py` | `scripts/replay_data.py` in action mode on the golden HDF5 file of `check_yam_replay.py`, with LeRobot export. | The feature names, feature shapes, fps, and each action value. Each joint state feature against the measured position of its joint in the HDF5 file, at 0 rad and 0 m. The replay runs the simulation again, so 001.2 shows whether that run is bit-equal. |
| `check_yam_demos.py` | `scripts/replay_data.py` in action mode on the vendored teleop demo of each of the 3 tasks, with LeRobot export. | Each value of each export. |
| `check_yam_mimic.py` | `scripts/mimic/annotate_demos.py` on each vendored teleop demo, `scripts/mimic/generate_dataset.py` with 1 trial on each vendored annotated demo, and the single-env and batched IK of the pot Mimic env. | The subtask boundaries, each generated dataset, and each IK action. |
| `check_yam_sysid.py` | `scripts/fit_sim_gains_isaaclab.py`: its `--test` recording, and a short fit on a recording of each YAM arm. | The fitted gains and the cost. |
| `check_yam_viewports.py` | The camera viewports that `scripts/launch_follower.py` opens, so the check needs a display. A pot env reset with domain randomization, the material properties stage, `randomize_robot_arms`, and the robot tint on. | Each viewport renders at least 1 frame in each step. Each gripper has one grasp beam after a teleoperation step. The set of prims under each robot prim root that the properties stage and the tint change. Each robot prim root has at least 1 such prim. |
| `check_yam_teleop.py` | The teleop RPC server and the handlers of the portal server, called in-process. The targets are action sequence 0 of `pot_000000.npz`. The portal server binds its socket when it starts, and the check sends no data over it. | Each joint target and each joint position that the RPC returns. |
| `check_yam_policy.py` | `PotProgram` through `YamActionChunkPolicy`, closed loop, for 1 episode on each of the 3 sequences. | Each action at each step. |
| `check_robot_timing.py` | The YAM env, and an env for a copy of the YAM spec with `physics_dt_s` 0.001 and `decimation` 25. | The physics time step and the decimation of each running env. The YAM env gives 0.00833333333333 s and 4, and the copy gives 0.001 s and 25. These values come from prd T15 and T16. |
| `check_yam_overlays.py` | `capture_placements` of `simscale/evaluation/overlays.py` for the pot task, with instance `000000` and base seed 0. | Each pose in `manifest.json`. Each top camera image renders at least 1 frame. |
| `check_yam_benchmark.py` | `scripts/eval/benchmark_eval_throughput.py` for a few steps, with the tracked pot and cooktop assets of instance `000000` in `objects/`, and 1 captured camera frame. | The exit code is 0, and the captured frame is not empty. It compares no action values. T4 tests the action layout that the script reads after 001.27. |

`scripts/checks/run_yam_baseline.py` runs each available YAM check in a separate process. It then runs T11 if the test exists. The runner exits non-zero if any check or test fails. With `--only`, it runs just the listed checks, given as comma-separated filenames. An unknown or missing filename is an error. The runner passes `--repeat` to each selected YAM check. The following command runs the full baseline.

`uv run --locked python scripts/checks/run_yam_baseline.py`

The vendored demo data is in `scripts/checks/data/demos/`. It holds 1 teleop demo, 1 annotated demo, and the object assets of instance `000000` of each task. Work item 001.3 copies these files unchanged from the Hugging Face dataset `simscale-agentic/simscale-datasets`, folder `human_source`. Its PR body names the dataset revision. The PR copies these files unchanged, so they count as zero lines.

When a `--repeat` criterion of a baseline work item fails, stop the task. Change this design before any later work item.

## Work items

Each estimate counts added and deleted lines, including tests, check scripts, and changes to `PENDING`. The file lists name the tests that each item adds or changes. An unchanged test adds no lines. The refactor estimates use the differences between adjacent stack branches, with the changes each item describes. All line counts in the work items are estimates unless marked `verified`.

Each work item from 001.9 on requires the baseline check. It clears the files listed below from `PENDING`. It also clears each T11 site that its stack change clears.

| Work item | Files that it removes from `PENDING` |
| --- | --- |
| 001.11 | `simscale/envs/yam_bimanual_scene.py` |
| 001.15 | `simscale/sysid/numerics.py`, `simscale/sysid/isaaclab.py`, `scripts/fit_sim_gains_isaaclab.py` |
| 001.17 | `simscale/envs/tasks/yam_bimanual_env_cfg.py` |
| 001.18 | `simscale/sysid/task_settings.py` |
| 001.20 | `simscale/envs/mimic/hang_mug_on_tree_mimic_env.py`, `simscale/envs/mimic/put_charger_in_drawer_mimic_env.py`, `simscale/envs/mimic/put_pot_on_cooktop_mimic_env.py`, `simscale/envs/tasks/put_charger_in_drawer_manager.py`, `simscale/evaluation/overlays.py`, `simscale/utils/grasp.py`, `simscale/robot/robot.py` |
| 001.22 | `simscale/envs/mimic/yam_mimic_env.py`, `simscale/utils/mimic_patches.py` |
| 001.23 | `scripts/launch_follower.py`, `simscale/teleoperation/portal_server.py`, `simscale/teleoperation/teleop_server.py` |
| 001.24 | `scripts/replay_data.py`, `simscale/utils/perception.py`, `simscale/utils/replay.py`, `simscale/domain_randomization/events.py` |
| 001.25 | `simscale/utils/recorders.py`, `simscale/envs/tasks/yam_bimanual_env.py` |
| 001.26 | `simscale/evaluation/programs/scripted_policy.py`, `simscale/evaluation/yam_policy_wrapper.py` |
| 001.28 | `simscale/robot/spec.py`, `simscale/envs/tasks/put_charger_in_drawer_manager_cfg.py` |
| 001.29 | `simscale/envs/mimic/hang_mug_on_tree_mimic_env_cfg.py`, `simscale/envs/mimic/put_charger_in_drawer_mimic_env_cfg.py`, `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`, `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`, `simscale/robot/bimanual_robot.py`, `simscale/utils/physics_events.py` |

Each item that removes a file from `PENDING` also lists `tests/test_no_fixed_robot_names.py`.

### Work item 001.1 Replay check

Branch: `task/001.1-replay-check`

Estimate: 457. At `c30f75b`, PR #84 adds 456 lines, including 107 in `tests/test_check_common.py`. This is `verified` by `git diff --numstat 816a5f1...c30f75b`. The replay check first uses the helpers and gives the runner its first check. A separate helper or runner PR would have no replay to verify against the golden files. [PR #84](https://github.com/Ruofan-AI/simscale/pull/84) records the size exception for this item alone.

`check_yam_replay.py` passes the width of 14 columns from T4 to the shared reader. The reader rejects any other width before replay. The runner lists all planned YAM checks from this item on, so later checks need no runner edits.

Files:

- `scripts/checks/check_common.py`
- `scripts/checks/run_yam_baseline.py`
- `scripts/checks/check_yam_replay.py`
- `scripts/checks/data/golden/yam_replay.hdf5`
- `scripts/checks/data/golden/yam_replay_targets.npz`
- `tests/test_check_common.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.1.1 | 2 runs give equal values. | `uv run --locked python scripts/checks/check_yam_replay.py --headless --repeat` |
| 001.1.2 | The check passes against its golden files. | `uv run --locked python scripts/checks/check_yam_replay.py --headless` |
| 001.1.3 | The helpers reject invalid inputs and detect changes in recorded values. | `proposed` `uv run --locked python -m unittest discover -s tests -p test_check_common.py` |

### Work item 001.2 LeRobot export check

Branch: `task/001.2-lerobot-check`

Estimate: 150

Files:

- `scripts/checks/check_yam_lerobot.py`
- `scripts/checks/data/golden/yam_lerobot.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.2.1 | 2 runs give equal values. | `uv run --locked python scripts/checks/check_yam_lerobot.py --headless --repeat` |
| 001.2.2 | T13 and T14 pass. | `uv run --locked python scripts/checks/check_yam_lerobot.py --headless` |

### Work item 001.3 Demo data and demo replay check

Branch: `task/001.3-demo-check`

Estimate: 150

Files:

- `scripts/checks/check_yam_demos.py`
- `scripts/checks/data/demos/`
- `scripts/checks/data/golden/yam_demos.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.3.1 | 2 runs give equal values. | `uv run --locked python scripts/checks/check_yam_demos.py --headless --repeat` |
| 001.3.2 | The check passes against its golden files. | `uv run --locked python scripts/checks/check_yam_demos.py --headless` |

### Work item 001.4 Mimic check

Branch: `task/001.4-mimic-check`

Estimate: 220

Files:

- `scripts/checks/check_yam_mimic.py`
- `scripts/checks/data/golden/yam_mimic.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.4.1 | 2 runs give equal values. | `uv run --locked python scripts/checks/check_yam_mimic.py --headless --repeat` |
| 001.4.2 | The check passes against its golden files. | `uv run --locked python scripts/checks/check_yam_mimic.py --headless` |

### Work item 001.5 Sysid and viewport checks

Branch: `task/001.5-sysid-viewport-checks`

Estimate: 240. The sysid check takes about 130 lines and the viewport check about 110, including the grasp beams.

Files:

- `scripts/checks/check_yam_sysid.py`
- `scripts/checks/check_yam_viewports.py`
- `scripts/checks/data/golden/yam_sysid.npz`
- `scripts/checks/data/golden/yam_viewports.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.5.1 | 2 sysid runs give equal values. | `uv run --locked python scripts/checks/check_yam_sysid.py --headless --repeat` |
| 001.5.2 | The sysid check passes against its golden file. | `uv run --locked python scripts/checks/check_yam_sysid.py --headless` |
| 001.5.3 | Each viewport renders at least 1 frame per step. Each gripper has one beam after a teleoperation step. The randomization targets match the golden file. | `uv run --locked python scripts/checks/check_yam_viewports.py` |

### Work item 001.6 Teleop and policy checks

Branch: `task/001.6-teleop-policy-checks`

Estimate: 210. `check_yam_teleop.py` about 100, and `check_yam_policy.py` about 110.

Files:

- `scripts/checks/check_yam_teleop.py`
- `scripts/checks/check_yam_policy.py`
- `scripts/checks/data/golden/yam_teleop.npz`
- `scripts/checks/data/golden/yam_policy.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.6.1 | 2 runs of each check give equal values. | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_teleop.py,check_yam_policy.py --repeat` |
| 001.6.2 | Both checks pass against their golden files. | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_teleop.py,check_yam_policy.py` |

### Work item 001.7 Overlay and benchmark checks

Branch: `task/001.7-overlay-benchmark-checks`

Estimate: 150. `check_yam_overlays.py` about 90, and `check_yam_benchmark.py` about 60.

Files:

- `scripts/checks/check_yam_overlays.py`
- `scripts/checks/check_yam_benchmark.py`
- `scripts/checks/data/golden/yam_overlays.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.7.1 | 2 runs of the overlay check give equal values. | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_overlays.py --repeat` |
| 001.7.2 | Both checks pass. | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_overlays.py,check_yam_benchmark.py` |

### Work item 001.8 T11 test

Branch: `task/001.8-t11-test`

Estimate: 250. The six site rules take about 140 lines and `PENDING` takes 34. File selection, import checks, and tests take the remaining 76.

The test uses sample paths and source text to check both sides of R3. It accepts a YAM name in a robot package and a YAM check. It reports the same name in a shared helper, the runner, and the timing check. It rejects imports of a YAM check with or without an alias, even in `PENDING`. The cases also distinguish a body lookup from a config key and a fixed column from a batch row.

Files:

- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.8.1 | The test passes with all 34 files in `PENDING`. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |
| 001.8.3 | The test distinguishes allowed paths, imports, body lookups, and indices from violations of R3. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |

### Work item 001.9 Gripper direction

Branch: `task/001.9-gripper-direction`

Estimate: 250. `GripperSpec` and its 6 methods about 70, its parse about 30, the 9 direction compares about 50, and the test about 100.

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
| 001.9.1 | T9 and T10 pass. | `uv run --locked python -m unittest discover -s tests -p test_gripper.py` |
| 001.9.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.10 Manipulator table records

Branch: `task/001.10-manipulator-table`

Estimate: 250. The records about 90, the parse and `manipulator_for` about 65, the YAML table about 40, and the tests about 55. The existing arm pose and finger accessors of `RobotSpec` read the new records, so each record has a user outside the tests.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/configs/robot/yam.yaml`
- `tests/test_robot_table.py`
- `tests/test_manipulator.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.10.1 | T1, T2, and T3 pass. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| 001.10.2 | T5 passes. | `uv run --locked python -m unittest discover -s tests -p test_manipulator.py` |
| 001.10.3 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.11 YAM articulations from the table

Branch: `task/001.11-articulation-builder`

Estimate: 245. This includes about 40 lines for T8 and the change to `PENDING`. The builder starts from `stack/05` without its robot registry. It adds the `usd_path` of each articulation and the check of the table names against the USD. It also adds the gains and effort check, the effort limits in `yam.yaml`, and the README lines. The YAM scene imports the YAM articulation builder.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `simscale/envs/yam_bimanual_scene.py`
- `simscale/configs/robot/yam.yaml`
- `simscale/configs/tasks/hang_mug_on_tree.yaml`
- `tests/test_robot_table.py`
- `tests/test_no_fixed_robot_names.py`
- `README.md`

`README.md:635-638` and the `arms:` example at `:877` tell users to set gains under `robot.arms.left`. This work item changes them to the articulation table.

| ID | Criterion | Check |
| --- | --- | --- |
| 001.11.1 | T8 passes. A table with an arm or gripper joint that has no gains or no effort limit is rejected. The error names each such joint. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| 001.11.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.12 Runtime arms by name

Branch: `task/001.12-runtime-arms`

Estimate: 225. The `robot.py` part of `stack/07` is 124, less `eef_pose_w` and `measured_action`. `ManipulatorIndices` and `resolve_indices` for all articulations are about 45, and the test is about 65. The runtime robot gives `arm(side)` by `Side`, where `stack/07` gives `arm(arm_name)` by name.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/robot.py`
- `tests/test_resolve_indices.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.12.1 | T6 passes. A missing PhysX name raises 1 error that names each missing name. | `uv run --locked python -m unittest discover -s tests -p test_resolve_indices.py` |
| 001.12.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.13 Grasp checks by runtime arm

Branch: `task/001.13-grasp-runtime-arm`

Estimate: 80, the `grasp.py` part of `stack/07`. No new test is needed. The viewport check counts the grasp beams, and the mug and drawer demos exercise the two grasp assists.

Files:

- `simscale/utils/grasp.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.13.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.14 Sysid on table arms

Branch: `task/001.14-sysid-table`

Estimate: 267, from `stack/06`. It is above 250 because 217 of its lines delete the old sysid arm code. `AGENTS.md` asks to delete code that the change makes unused in the same change. It keeps each command-line option of `scripts/fit_sim_gains_isaaclab.py` that `check_yam_sysid.py` uses. No new test is needed. The sysid check compares fitted gains and cost, and the demo check replays recorded actions.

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
- `README.md`

`README.md:963` calls `robot.controller_gains(side)`, and `:967` describes it. `stack/06` replaces it with `controller_gains(spec, articulation)` in `simscale/robot/yam/yam.py`, so this work item changes those lines.

| ID | Criterion | Check |
| --- | --- | --- |
| 001.14.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.15 Sysid arm width from the table

Branch: `task/001.15-sysid-width`

Estimate: 215. This includes 32 lines for the input tests and 3 deletions from `PENDING`. It clears the T11 sites in the three files that this item removes from `PENDING`. Examples are `simscale/sysid/isaaclab.py:55`, `simscale/sysid/numerics.py:46`, and `scripts/fit_sim_gains_isaaclab.py:85-95`. The `--test` recording of `fit_sim_gains_isaaclab.py` excites 2 joints by position and starts from 12 positional gains. The `sysid_test` block of `yam.yaml` holds the same joint names, excitation values, and gains. This preserves the sysid golden file. `RobotSpec` parses that block. The plot grid at `scripts/fit_sim_gains_isaaclab.py:160` takes its size from the arm joint count. `ArmRollout` sets `num_envs` from the arm joint count, where `origin/stack/06-sysid-table:simscale/sysid/isaaclab.py:23` has the default 13. The retry count `range(6)` at `simscale/sysid/numerics.py:104` becomes `DAMPING_RETRIES` with the same value.

Files:

- `simscale/sysid/isaaclab.py`
- `simscale/sysid/numerics.py`
- `scripts/fit_sim_gains_isaaclab.py`
- `simscale/configs/robot/yam.yaml`
- `simscale/robot/spec.py`
- `tests/test_robot_table.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.15.1 | The baseline check passes. Its sysid check runs each changed production module. | `uv run --locked python scripts/checks/run_yam_baseline.py` |
| 001.15.2 | The parser rejects a `sysid_test` joint that the table does not name. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |

### Work item 001.16 Action and observation terms from the table

Branch: `task/001.16-configure-robot`

Estimate: 175, from `stack/08`. The observation keys come from `simscale/robot/manipulator.py`, which owns the data-file key formats. No new test is needed. The replay check compares joint targets and recorded observations at each step.

Files:

- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/yam_bimanual_env_cfg.py`
- `simscale/utils/perception.py`
- `simscale/robot/manipulator.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.16.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.17 Robot events from the table

Branch: `task/001.17-robot-events`

Estimate: 161, including one deletion from `PENDING`. The event changes come from `stack/09`, plus the docstring site that remains in `yam_bimanual_env_cfg.py`. `stack/09` changes the order of the reset events, and resets 6 joints of each arm in place of 8. That changes the seeded object poses. This item keeps the order and the joints of the reset events at `2daf695`, so each check that resets an env matches its golden files. No new test is needed. The demo check compares the exports after reset for all three tasks.

Files:

- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/yam_bimanual_env_cfg.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.17.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.18 Robot timing

Branch: `task/001.18-robot-timing`

Estimate: 206, including one deletion from `PENDING`. `stack/10` is 95 including the config test, the sysid fixes are about 15, and `check_robot_timing.py` is about 95. The sysid fixes read the time step from `RobotSpec.simulation`. They also replace each built name `f"{side}_arm"` in `simscale/sysid/task_settings.py` with `RobotSpec.manipulator_for`.

Files:

- `scripts/checks/check_robot_timing.py`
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
- `tests/test_no_fixed_robot_names.py`
- `README.md`

`README.md:663`, `README.md:687`, and the lines after `:687` tell users to set the simulation rate and the time step in `defaults.yaml`. This work item changes them to `simscale/configs/robot/yam.yaml`.

| ID | Criterion | Check |
| --- | --- | --- |
| 001.18.1 | T15 and T16 pass. | `uv run --locked python scripts/checks/check_robot_timing.py --headless` |
| 001.18.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.19 Env step through the action layout

Branch: `task/001.19-env-step-layout`

Estimate: 240. Allow 134 lines for `stack/11`, 56 for `ActionLayout` and `set_mirror_targets`, 40 for tests, and 10 for the figure. `stack/11` deletes `YamRobot`, and the env builds `BimanualRobot` with the YAM spec. This item updates the `YamRobot` references in `README.md` and `media/robot_model.svg`. The figure loses the `YamRobot` box, about 10 lines. `README.md` is a document, so its lines count as zero.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/robot.py`
- `simscale/robot/spec.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/yam_bimanual_scene.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `tests/test_action_layout.py`
- `README.md`
- `media/robot_model.svg`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.19.1 | T4 and T7 pass. | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| 001.19.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.20 Task managers and Mimic end effectors

Branch: `task/001.20-mimic-eef`

Estimate: 245, including 7 deletions from `PENDING`. The code comes from `stack/12` and `stack/13` without the direction compares that 001.9 moved. It adds `eef_pose_w` and `measured_action` to the runtime arms with their first callers. It writes `self.robot.arm(Side.LEFT)` and `self.robot.arm(Side.RIGHT)` where the stack writes `self.robot.left_arm` and `self.robot.right_arm`. It also does this at `put_charger_in_drawer_manager.py:450`. It clears the docstring sites that remain in `robot.py` and `grasp.py`. It rewrites the quaternion index `[6, 3, 4, 5]` at `simscale/evaluation/overlays.py:63` without a width constant. No new test is needed. The Mimic check compares generated trajectories and the overlay check compares poses.

Files:

- `simscale/robot/robot.py`
- `simscale/utils/grasp.py`
- `simscale/envs/tasks/hang_mug_on_tree_manager.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager.py`
- `simscale/evaluation/overlays.py`
- `simscale/envs/mimic/hang_mug_on_tree_mimic_env.py`
- `simscale/envs/mimic/put_charger_in_drawer_mimic_env.py`
- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env.py`
- `simscale/configs/tasks/hang_mug_on_tree.yaml`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.20.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.21 Mimic batched IK

Branch: `task/001.21-mimic-batched-ik`

Estimate: 108, from `stack/14`. No new test is needed. The Mimic check compares the action from batched IK.

Files:

- `simscale/envs/mimic/yam_mimic_env.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.21.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.22 Mimic single-env IK and Mimic patches

Branch: `task/001.22-mimic-single-ik`

Estimate: 247, including 2 deletions from `PENDING`. The code comes from `stack/15` (200) and `stack/36` (42), plus the `PHYSX_BASE_DOF` name, which `NOT_WIDTHS` lists. No new test is needed. The Mimic check compares single-env IK actions and generated trajectories.

Files:

- `simscale/envs/mimic/yam_mimic_env.py`
- `simscale/utils/mimic_patches.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.22.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.23 Teleop RPC through the layout

Branch: `task/001.23-teleop-rpc-layout`

Estimate: 199, including 3 deletions from `PENDING`. The code comes from `stack/16`, plus the 3 docstring sites that remain in `teleop_server.py`, plus 10 lines in the teleop check. `stack/16` replaces the RPC methods `get_left_joint_pos`, `get_right_joint_pos`, `get_left_gripper_pos`, and `get_right_gripper_pos` with `get_joint_pos` and `measured_action`. It also deletes the portal handler `_joint_positions`. The teleop check calls them, so this item moves the check to their replacements. No new test is needed. The teleop check compares the same targets and positions through the new methods.

Files:

- `scripts/launch_follower.py`
- `simscale/teleoperation/portal_server.py`
- `simscale/teleoperation/teleop_server.py`
- `scripts/checks/check_yam_teleop.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.23.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.24 Viewports, replay, and prim roots by the table

Branch: `task/001.24-viewports-replay`

Estimate: 210, including 4 deletions from `PENDING`. The changes from `stack/17` and `stack/19` account for 176 lines. The prim roots in `simscale/domain_randomization/events.py` add about 30. No new test is needed. The viewport check covers cameras and randomization targets. The demo check compares replayed exports.

Files:

- `scripts/launch_follower.py`
- `simscale/utils/perception.py`
- `scripts/mimic/annotate_demos.py`
- `scripts/replay_data.py`
- `simscale/utils/replay.py`
- `simscale/domain_randomization/events.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.24.1 | The baseline check passes. It includes the viewport check. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.25 LeRobot layout from the table

Branch: `task/001.25-lerobot-layout`

Estimate: 244, including 30 lines for action layout tests and 2 deletions from `PENDING`. The code comes from `stack/20` (193) plus the `ActionLayout` name and segment methods, and the docstring site that remains in `yam_bimanual_env.py`.

Files:

- `scripts/replay_data.py`
- `simscale/envs/manipulation_env.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/utils/recorders.py`
- `simscale/robot/manipulator.py`
- `tests/test_action_layout.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.25.1 | T4 and T7 pass. | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| 001.25.2 | The baseline check passes. It includes T13 and T14. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.26 Policy programs by the layout

Branch: `task/001.26-policy-layout`

Estimate: 192, including 2 deletions from `PENDING`. The YAM parts of `stack/61` are about 150, and the YAM part of its `tests/test_policy_wrapper.py` is about 40. The OpenArm lines of `stack/61` stay out.

Files:

- `simscale/evaluation/programs/scripted_policy.py`
- `simscale/evaluation/yam_policy_wrapper.py`
- `tests/test_policy_wrapper.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.26.1 | The policy wrapper splits and joins YAM actions in the order of T4. | `uv run --locked python -m unittest discover -s tests -p test_policy_wrapper.py` |
| 001.26.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.27 Delete `YamActionLayout`

Branch: `task/001.27-delete-yam-action-layout`

Estimate: 95, from `stack/18`. No new test is needed. The benchmark check runs the last caller with the new layout. T4 checks the YAM action columns.

Files:

- `scripts/eval/benchmark_eval_throughput.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/action.py`
- `README.md`

`README.md:467` and `:1103` link to `simscale/robot/yam/action.py`, and `:1158` lists it in the file tree. This work item points the links at the manipulator table in `simscale/configs/robot/yam.yaml`, and removes the file tree line.

| ID | Criterion | Check |
| --- | --- | --- |
| 001.27.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.28 Drop the remaining per-side robot keys

Branch: `task/001.28-drop-side-keys`

Estimate: 157, including 2 deletions from `PENDING`. `stack/21` is 283, but the earlier work items delete the accessors and keys that they make unused. This item deletes only what remains. It reads the drawer arm at `put_charger_in_drawer_manager_cfg.py:204` with `spec.manipulator_for(Side.RIGHT)`, where `stack/21` writes `spec.manipulator("right_arm")`. It clears the 3 docstring sites that remain in `spec.py`. No new test is needed. The robot table tests read the revised config, and the demo check covers all three tasks.

Files:

- `simscale/configs/robot/yam.yaml`
- `simscale/configs/tasks/put_charger_in_drawer.yaml`
- `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager_cfg.py`
- `simscale/robot/spec.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.28.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.29 Remaining YAM names

Branch: `task/001.29-no-fixed-names`

Estimate: 175. The remaining sites take about 140 lines. Removing `PENDING` and requiring zero sites takes about 20. It deletes the `left_arm` and `right_arm` attributes of `BimanualRobot`, about 15. 001.20 moves their last caller outside `bimanual_robot.py`, and this item changes `is_grasping` at `bimanual_robot.py:42-43`. The YAM joint target `fixed_joint_target` at `put_charger_in_drawer_mimic_env_cfg.py:156` moves to `put_charger_in_drawer.yaml` as a map from joint name to angle. `README.md:1245` names the deleted attributes, so this item changes it. No new test is needed. The existing T11 test now rejects every remaining site in shared code. The Mimic check compares generated trajectories for all three tasks.

Files:

- `simscale/robot/bimanual_robot.py`
- `simscale/envs/mimic/hang_mug_on_tree_mimic_env_cfg.py`
- `simscale/envs/mimic/put_charger_in_drawer_mimic_env_cfg.py`
- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`
- `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`
- `simscale/utils/physics_events.py`
- `simscale/configs/tasks/put_charger_in_drawer.yaml`
- `tests/test_no_fixed_robot_names.py`
- `README.md`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.29.1 | T11 finds no sites in shared code. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.29.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

## Child tasks

none
