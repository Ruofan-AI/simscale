"""Replay the 3 pot action sequences open loop in the YAM env and record them to HDF5.

The check compares each joint target, each HDF5 dataset, the physics time step,
and the decimation with the golden files in ``scripts/checks/data/golden/``.
"""

import argparse
import tempfile
from pathlib import Path

import check_common
from simscale.envs.launcher import add_simulation_args, launch_app

TASK = "PutPotOnCooktop-v0"
HDF5_NAME = "yam_replay.hdf5"
TARGETS_NAME = "yam_replay_targets.npz"
OUTPUT_NAMES = [HDF5_NAME, TARGETS_NAME]
PROGRAM = check_common.REPO_ROOT / "simscale/evaluation/programs/data/pot_000000.npz"
ASSETS = {
    "pot": str(check_common.REPO_ROOT / "objects/Pot_eval/cooking_pot_000000"),
    "cooktop": str(check_common.REPO_ROOT / "objects/Cooktop_eval/induction_cooktop_000000"),
}

parser = argparse.ArgumentParser(description=__doc__)
check_common.add_check_args(parser)
add_simulation_args(parser)
parser.set_defaults(device="cpu", camera_renderer="isaac_rtx")
args = parser.parse_args()
if args.repeat and args.write_golden:
    parser.error("--repeat and --write-golden exclude each other")
if args.repeat:
    raise SystemExit(check_common.run_twice(OUTPUT_NAMES))
if args.write_golden:
    check_common.assert_golden_code()
simulation_app = launch_app(args)

import numpy as np
import torch
import isaaclab.utils.math as pose_math

from simscale.teleoperation.teleop_server import TeleopManagerWrapper
from simscale.utils.task_creation import create_task_environment


def place_object(env, name: str, pose: np.ndarray) -> None:
    matrix = torch.as_tensor(pose, device=env.device)[None]
    root_pose = torch.cat((matrix[:, :3, 3], pose_math.quat_from_matrix(matrix[:, :3, :3])), dim=-1)
    env.scene[name].write_root_pose_to_sim_index(root_pose=root_pose)
    env.scene[name].write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))


def replay(output_dir: Path) -> None:
    env = create_task_environment(
        task_name=TASK,
        assets_instance_paths=ASSETS,
        init_joint_pos_randomization=0.0,
        mode="teleoperation",
        device=args.device,
        enable_gripper_grasp_clamp=True,
        enable_grasp_ray_viz=False,
    )
    try:
        env.cfg.env_name = TASK
        check_common.assert_layer_units(env.sim.stage)
        recorder = TeleopManagerWrapper(env, output_dir=str(output_dir), output_filename=Path(HDF5_NAME).stem,
                                        demos_per_asset=3, flush_every_n_steps=100)
        recorder.set_recording_assets(ASSETS)
        env.reset(seed=0)
        outputs = {"physics_dt_s": np.float64(env.physics_dt), "decimation": np.int64(env.cfg.decimation)}
        with np.load(PROGRAM) as program:
            for sequence, length in enumerate(program["lengths"]):
                place_object(env, "pot", program["pot_pose"][sequence])
                place_object(env, "cooktop", program["cooktop_pose"][sequence])
                recorder.start_recording()
                targets = []
                for action in program["actions"][sequence, :length]:
                    recorder.step(torch.as_tensor(action[None], device=env.device))
                    targets.append([env.scene[arm].actuators.target_command.position.torch[0].cpu().numpy().copy()
                                    for arm in ("left_arm", "right_arm")])
                recorder.save_trajectory()
                targets = np.asarray(targets)
                if len(np.unique(targets.reshape(len(targets), -1), axis=0)) < 2:
                    raise check_common.CheckFailed(f"Sequence {sequence}: the joint targets do not change")
                outputs[f"joint_targets_{sequence}"] = targets
        recorder.close()
        np.savez(output_dir / TARGETS_NAME, **outputs)
        print(f"[CHECK] physics dt {env.physics_dt!r} s, decimation {env.cfg.decimation}")
    finally:
        env.close()


exit_code = 1
try:
    check_common.print_platform()
    with tempfile.TemporaryDirectory() as temporary:
        output_dir = args.output_dir or Path(temporary)
        output_dir.mkdir(parents=True, exist_ok=True)
        replay(output_dir)
        exit_code = check_common.finish(args, OUTPUT_NAMES, output_dir)
finally:
    check_common.close_app(simulation_app, exit_code)
