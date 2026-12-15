# 001 Robot manipulator table: product requirements

Reviewed against: none

## Answer

simscale finds each YAM joint, body, articulation, and action column by name, through a manipulator table in the robot config. So Python code outside the robot packages and the YAM checks needs no change for the joints, bodies, articulations, and actions of a new robot.

## Problem

Code outside the YAM robot package finds YAM joints and action columns at fixed positions. These examples are `verified` on `origin/main` at commit `2daf695`:

- `simscale/utils/perception.py:49` reads the arm joints as `joint_pos.torch[:, :6]`.
- `simscale/utils/perception.py:66` reads the finger joint as `joint_pos.torch[:, 6]`.
- `simscale/envs/mimic/yam_mimic_env.py:281` reads the arm columns of the action as `actions[:, :6]` and `actions[:, 7:13]`.
- `simscale/evaluation/programs/scripted_policy.py:59` reads the arm joints as `joint_pos.torch[:, :6]`.
- `simscale/utils/recorders.py:940` to `:945` list the LeRobot feature names for 6 arm joints on each side.

These positions are true only for YAM. Each YAM arm is one articulation with 6 arm joints and 2 finger joints. This is `verified` with a `pxr` traversal of `simscale/robot/yam/arm/yam.usd` that lists each `UsdPhysics.Joint` prim. Commit `a3ffa02` says that OpenArm has 7 arm joints on each side, in one articulation that interleaves the joints of both arms.

With fixed positions, such a robot fails in two ways. Some code reads and drives the wrong joints with no error. Other code stops with an error, such as `simscale/envs/mimic/yam_mimic_env.py:313`, which accepts only 6 joint targets.

This problem affects each developer who adds a robot to simscale. The OpenArm port is the first case.

## Goal

The YAM manipulator table holds all YAM-specific joint names, body names, and articulation names that code outside `simscale/robot/yam/` uses. A YAM task file in `simscale/configs/tasks/` can also name YAM joints and articulations, because it configures a YAM task. The YAM checks are the files `scripts/checks/check_yam_*.py`. They can also name each YAM joint, body, and articulation, because they test only YAM. The simulation workflows read and drive YAM through that table. YAM gives the same joint targets, recordings, dataset features, and simulation timing as at `2daf695`.

## Requirements

- R1. Each robot defines an ordered table of manipulators. Each manipulator names its articulation, its arm joints, its gripper joints, its end-effector body, its attach body, its finger bodies, and its home pose.
- R2. Each gripper states its open position and its closed position. Code gets the closing direction from these two positions. No code assumes that closing increases or decreases a joint position.
- R3. Python code under `simscale/` and `scripts/` finds each joint, body, articulation, and action column through the table. It uses no fixed position and no YAM name. The package of each robot, such as `simscale/robot/yam/`, is exempt. So are `scripts/run_yam_hardware.py` and the YAM checks. Code under `simscale/` imports nothing from them.
- R4. The action layout comes from the table. For each manipulator in table order, the layout has its arm joint targets, then one gripper target.
- R5. When the table names a joint or a body that an articulation does not have, the run stops at startup. The error names each missing name of each manipulator.
- R6. Each robot sets its physics time step and its control decimation. The environment uses the values of its robot.
- R7. YAM keeps its current behavior. Its action layout, joint targets, recorded values, LeRobot features, physics time step, and control decimation do not change.

## Out of scope

- The OpenArm robot, its assets, and its actuator model.
- The choice of a robot by name in the task config or on the command line.
- `packages/joylo`, `packages/robot_control`, and `scripts/run_yam_hardware.py`. They drive only the YAM hardware, so the YAM joint order is correct there. T11 does not check them.
- Quest 3 teleop.
- New tasks, and changes to the YAM gains or the YAM calibration.

## Acceptance criteria

| ID | Criterion | Check |
| --- | --- | --- |
| T1 | The YAM table has 2 manipulators, left then right, in the articulations `left_arm` and `right_arm`. Each has the arm joints `joint1` to `joint6`, the command joint `left_finger`, and the mirror joint `right_finger`. | command |
| T2 | Each YAM manipulator has the end-effector body `link_6`, the attach body `link_6`, and the finger bodies `left_finger` and `right_finger`. Its home pose is 0 rad on each arm joint. | command |
| T3 | Each YAM gripper is open at -0.0475 m and closed at 0.0 m. | command |
| T4 | The YAM action has 14 columns: left arm 0 to 5, left gripper 6, right arm 7 to 12, right gripper 13. | command |
| T5 | A manipulator that lacks a field of R1 is rejected. A home pose with a length other than the arm joint count is rejected. Each error names the field. | command |
| T6 | A test robot has 2 manipulators of 7 arm joints in 1 articulation with interleaved joints. Each joint and body name gives its index in that articulation. | command |
| T7 | The test robot of T6 gets 1 action column for each arm joint and 1 for each gripper, in table order. | command |
| T8 | When 2 manipulators each name a joint or a body that the articulation does not have, startup stops. The error names each missing name of both manipulators. | command |
| T9 | Closure is 0 at the open position and 1 at the closed position. This is true when the closed position is higher and when it is lower. | command |
| T10 | Take a gripper that closes toward a lower position and its mirror that closes toward a higher position. Each grasp check and each gripper command gives the same result for both. | command |
| T11 | The files of T11 are the Python files under `simscale/` and `scripts/` that R3 does not exempt. A developer who adds a robot edits none of them for joint, body, articulation, or action access. None indexes a joint, body, or action vector at a fixed position. None names a YAM joint, body, or articulation. | command |
| T12 | YAM replays each of the 3 action sequences in `simscale/evaluation/programs/data/pot_000000.npz`. At each control step, it gets the same joint targets as at `2daf695`. The tolerance is 0 rad and 0 m. | command |
| T13 | A YAM LeRobot export of the T12 replay has the same feature names, feature shapes, fps, and action values as at `2daf695`. The tolerance for the action values is 0 rad and 0 m. | command |
| T14 | In the T13 export, each joint state feature holds the measured position of the joint that its name gives. | command |
| T15 | YAM runs with the physics time step 0.00833333333333 s and the control decimation 4, as at `2daf695`. These values come from the YAM robot config. | command |
| T16 | For a test robot that sets the physics time step 0.001 s and the control decimation 25, the environment uses 0.001 s and 25. | command |
