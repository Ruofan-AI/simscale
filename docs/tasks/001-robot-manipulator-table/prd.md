# 001 Robot manipulator table: product requirements

Reviewed against: none

## Answer

simscale finds each robot joint, body, and action column by name, through a manipulator table that the robot defines. YAM keeps its current behavior, and a robot with another joint order can use the same code.

## Problem

Code outside the YAM robot package finds YAM joints and action columns at fixed positions. These examples are `verified` on `origin/main` at commit `2daf695`:

- `simscale/utils/perception.py:49` reads the arm joints as `joint_pos.torch[:, :6]`.
- `simscale/utils/perception.py:66` reads the finger joint as `joint_pos.torch[:, 6]`.
- `simscale/envs/mimic/yam_mimic_env.py:281` reads the arm columns of the action as `actions[:, :6]` and `actions[:, 7:13]`.
- `simscale/utils/recorders.py:940` lists the LeRobot feature names for 6 arm joints on each side.

These positions are true only for YAM. Each YAM arm is one articulation with 6 arm joints and 2 finger joints, `verified` in `simscale/robot/yam/arm/yam.usd`. The OpenArm port in commit `a3ffa02` says that OpenArm has 7 arm joints on each side. It also says that both arms are in one articulation, and that PhysX interleaves their joints. With fixed positions, such a robot reads and drives the wrong joints, and no error occurs.

This problem affects each person who adds a robot to simscale. The OpenArm port is the first case.

## Goal

A developer describes a robot as a table of manipulators. Each simscale workflow then reads and drives that robot by joint and body names. YAM gives the same joint targets, recordings, and dataset features as before the task.

## Requirements

- R1. Each robot defines an ordered table of manipulators. Each manipulator names its articulation, its arm joints, its gripper joints, its end-effector body, its attach body, its finger bodies, and its home pose.
- R2. Each gripper states its open position and its closed position. Code gets the closing direction from these two positions. No code assumes that closing increases or decreases a joint position.
- R3. Code outside the package of one robot finds each joint, body, and action column through the table. It uses no fixed position.
- R4. The action layout comes from the table. For each manipulator in table order, the layout has its arm joint targets, then one gripper target.
- R5. When the table names a joint or a body that the articulation does not have, the run stops at startup. The error names each missing name.
- R6. Each robot sets its physics time step and its control decimation.
- R7. YAM keeps its current behavior. Its action layout, joint targets, LeRobot features, physics time step, and control decimation do not change.

## Out of scope

- The OpenArm robot, its assets, and its actuator model.
- The choice of a robot by name in the task config or on the command line.
- Quest 3 teleop.
- New tasks, and changes to the YAM gains or the YAM calibration.

## Acceptance criteria

| ID | Criterion | Check |
| --- | --- | --- |
| T1 | The YAM table has 2 manipulators, left then right. Each has the arm joints `joint1` to `joint6`, the command joint `left_finger`, and the mirror joint `right_finger`. | command |
| T2 | Each YAM gripper is open at -0.0475 m and closed at 0.0 m. | command |
| T3 | The YAM action has 14 columns: left arm 0 to 5, left gripper 6, right arm 7 to 12, right gripper 13. | command |
| T4 | For a test robot with 2 manipulators in 1 articulation with interleaved joints, each joint and body name gives its index in that articulation. | command |
| T5 | The test robot of T4 gets 1 action column per arm joint and 1 per gripper, in table order. | command |
| T6 | A table that names a joint or a body that the articulation does not have stops startup. The error names each missing name. | command |
| T7 | Closure is 0 at the open position and 1 at the closed position. This is true when the closed position is higher and when it is lower. | command |
| T8 | No Python file under `simscale/` or `scripts/` outside `simscale/robot/yam/` indexes a joint vector or an action vector at a fixed position. | command |
| T9 | For each of the 3 episodes in `simscale/evaluation/programs/data/pot_000000.npz`, YAM gets the same joint targets at each control step as at `2daf695`. The tolerance is 0 rad and 0 m. | command |
| T10 | A YAM LeRobot export has the same feature names, feature shapes, and fps as at `2daf695`. | command |
| T11 | YAM runs with the physics time step and the control decimation of `2daf695`. These are 0.00833333333333 s and 4. | command |
