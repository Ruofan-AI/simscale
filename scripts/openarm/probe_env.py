"""Phase 3: build simscale's env path with ``robot: openarm`` and hold home through the generic API.

The scene is the OpenArm alone: no workstation, no task objects. The env takes its timing
from the robot spec (1 kHz physics, 40 Hz control). It steps ``--seconds`` holding home, reading
joint state only through ``env.robot.arm(name)`` and the proprioception terms, and compares
names, order and values with the Phase 1 probe's PhysX order and the Phase 2 trajectory's home hold.

    OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python scripts/openarm/probe_env.py --headless \
        --phase1 phase1.json --reference traj_port_62_a.npz --output env_hold.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np

from simscale.envs.launcher import add_simulation_args, launch_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--phase1", type=Path, required=True, help="probe_spawn.py --output JSON")
    parser.add_argument("--reference", type=Path, required=True, help="probe_trajectory.py --impl port npz")
    parser.add_argument("--output", type=Path, required=True)
    add_simulation_args(parser)
    args = parser.parse_args()
    session = launch_app(args)

    import torch
    from isaaclab.envs import mdp
    from isaaclab.managers import TerminationTermCfg
    from isaaclab.utils import configclass

    from simscale.configs import get_task_config, robot_overrides
    from simscale.envs.tasks.yam_bimanual_env import YamBimanualEnv, make_task_env
    from simscale.envs.tasks.yam_bimanual_env_cfg import YamBimanualEnvCfg
    from simscale.envs.yam_bimanual_scene import YamBimanualSceneCfg

    @configclass
    class RobotOnlySceneCfg(YamBimanualSceneCfg):
        workstation = None

    @configclass
    class NoRewardsCfg:
        pass

    @configclass
    class TimeoutCfg:
        time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)

    @configclass
    class RobotOnlyEnvCfg(YamBimanualEnvCfg):
        scene: RobotOnlySceneCfg = RobotOnlySceneCfg(num_envs=1, env_spacing=2.5)
        rewards: NoRewardsCfg = NoRewardsCfg()
        terminations: TimeoutCfg = TimeoutCfg()

    class RobotOnlyEnv(YamBimanualEnv):
        def get_current_task_info(self):
            return {}

        def _reset_task_progress(self, env_ids):
            pass

    config = get_task_config(None, "teleoperation", robot_overrides("openarm"))
    config.pop("workstation")  # the robot stands alone
    # The reference trajectory holds arena's home, not the workstation ready pose.
    from simscale.robot.openarm.openarm import HOME
    config["robot"]["manipulators"] = {name: {"home": list(HOME)} for name in ("left_arm", "right_arm")}
    env = make_task_env(RobotOnlyEnvCfg, RobotOnlyEnv, mode="teleoperation", resolved_config=config,
                        num_envs=1, enable_grasp_ray_viz=False)
    env.reset(warm_up=False)

    spec, layout = env.robot.spec, env.robot.layout
    asset = env.robot.arm("left_arm").asset
    phase1 = json.loads(args.phase1.read_text())
    reference = np.load(args.reference)
    ref_names = [str(n) for n in reference["names"]]

    home = layout.join({m.name: (torch.tensor([m.home], dtype=torch.float32),
                                 torch.tensor([m.gripper.open], dtype=torch.float32))
                        for m in spec.manipulators}, like=torch.zeros(1))
    steps = round(args.seconds / env.step_dt)
    by_name, obs_trace = [], []
    for _ in range(steps):
        obs, *_ = env.step(home)
        row = {}
        for name, arm in env.robot.arms.items():
            m = arm.manipulator
            row.update(zip(m.arm_joints, arm.arm_joint_pos()[0].tolist()))
            row[m.gripper.command_joint] = float(arm.gripper_pos()[0])
            mirror = asset.data.joint_pos.torch[0, arm.mirror_joint_ids].tolist()
            row.update(zip(m.gripper.mirror_joints, mirror))
        by_name.append(row)
        obs_trace.append(torch.cat([obs["policy"][f"{m.name}_joint_pos"][0] for m in spec.manipulators]
                                   + [obs["policy"][f"{m.side}_gripper_state"][0] for m in spec.manipulators]).numpy())

    q_env = np.array([[row[n] for n in ref_names] for row in by_name])  # in the reference's PhysX order
    q_ref = reference["q"][:steps]
    obs_from_api = np.array([[row[j] for m in spec.manipulators for j in m.arm_joints]
                             + [row[m.gripper.command_joint] for m in spec.manipulators] for row in by_name])
    home_by_name = {**{j: h for m in spec.manipulators for j, h in zip(m.arm_joints, m.home)},
                    **{j: m.gripper.open for m in spec.manipulators for j in m.gripper.joints}}
    drift = np.abs(q_env - np.array([home_by_name[n] for n in ref_names]))
    summary = {
        "robot": spec.name,
        "physics_dt": env.physics_dt, "step_dt": env.step_dt, "decimation": env.cfg.decimation,
        "device": str(env.device), "use_newton_actuators": env.cfg.sim.use_newton_actuators,
        "action_dim": env.action_manager.total_action_dim, "layout_dim": layout.dim,
        "action_terms": env.action_manager.active_terms,
        "articulations": list(spec.articulations),
        "physx_joint_names": list(asset.joint_names),
        "names_match_phase1": list(asset.joint_names) == phase1["joint_names_physx_order"],
        "names_match_reference": list(asset.joint_names) == ref_names,
        "steps": steps,
        "max_abs_diff_vs_reference_rad": float(np.abs(q_env - q_ref).max()),
        "per_joint_max_abs_diff_vs_reference": dict(zip(ref_names, np.abs(q_env - q_ref).max(axis=0).tolist())),
        "max_abs_dev_from_home": float(drift.max()),
        "final_dev_from_home": dict(zip(ref_names, (q_env[-1] - np.array([home_by_name[n] for n in ref_names])).tolist())),
        "obs_terms_equal_arm_api": bool(np.array_equal(np.array(obs_trace), obs_from_api)),
        "finite": bool(np.isfinite(q_env).all()),
    }
    np.savez(args.output, names=np.array(ref_names), q_env=q_env, q_ref=q_ref, obs=np.array(obs_trace))
    print(json.dumps(summary, indent=1))
    env.close()
    session.close()


if __name__ == "__main__":
    main()
