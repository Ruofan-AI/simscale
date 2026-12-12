"""Phase 2: run one open-loop joint-target trajectory on the calibrated OpenArm and save the states.

Runs unchanged in arena's Isaac Sim 6.1 venv and in simscale's 6.2 venv. ``--impl``
selects whose calibrated actuator drives the arms:

- ``arena``: arena's ``CalibratedActuatorCfg`` plus ``vr_drive.apply_profile``.
- ``port``: simscale's ``simscale.robot.openarm`` port.

``--armature`` gives both impls' arm actuators simscale's ``arm_armature``
(configs/robot/openarm.yaml); without it the joints keep the USD's (none). The run
saves the armature PhysX reports per joint.

Physics follows arena's verified Quest session (outputs/quest-desk-01/run.json):
CPU PhysX, 1 kHz physics, 40 Hz targets, explicit integration, vr-shoulder-kd30,
enhanced determinism, no fabric and no Newton actuators, as arena's
environments/object_transfer.py sets them. The robot is alone (no table, no objects).

    OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python scripts/openarm/probe_trajectory.py --impl port --output s.npz
    OMNI_KIT_ACCEPT_EULA=YES <arena>/runtime/arena/.venv/bin/python -I scripts/openarm/probe_trajectory.py \
        --impl arena --output a.npz [--armature]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ARENA_SRC = str(Path.home() / "Romoya/romoya-issac-arena/src")
ARENA_USD = str(Path.home() / "Romoya/romoya-issac-arena/outputs/calibrated-openarm-v4-download/robot.usdc")
SIMSCALE_ROOT = str(Path(__file__).resolve().parents[2])
PHYSICS_DT, CONTROL_DT = 0.001, 0.025
HOME = np.array([0, 0, 0, np.pi / 2, 0, 0, 0])
OPEN = 0.0472


def trajectory(names, lower, upper, seconds=60.0, seed=0):
    """40 Hz targets in PhysX joint order: 10 s home hold, 30 s multi-sine, 15 s reach moves, 5 s home."""
    rng = np.random.default_rng(seed)
    steps = round(seconds / CONTROL_DT)
    t = np.arange(steps) * CONTROL_DT
    home = np.array([OPEN if "finger" in n else HOME[int(n[-1]) - 1] for n in names])
    arm = np.array(["finger" not in n for n in names])
    target = np.repeat(home[None], steps, axis=0)

    # Multi-sine around a centre halfway between home and mid-range, ramped in and out over 2 s.
    centre = 0.5 * (home + 0.5 * (lower + upper))
    amplitude = np.minimum(0.35 * np.minimum(centre - lower, upper - centre), 0.8)
    freq = rng.uniform(0.1, 0.4, len(names))
    phase = rng.uniform(0, 2 * np.pi, len(names))
    sweep = (t >= 10) & (t < 40)
    ts = t[sweep] - 10
    ramp = np.clip(np.minimum(ts, 30 - ts) / 2.0, 0, 1)[:, None]
    wave = centre + amplitude * np.sin(2 * np.pi * freq * ts[:, None] + phase)
    target[sweep] = home + ramp * (wave - home)

    # Three reach poses in the inner 60% of each range: 1 s linear move, 4 s hold; then 1 s back home.
    waypoints = [home] + [lower + (upper - lower) * rng.uniform(0.2, 0.8, len(names)) for _ in range(3)] + [home]
    for k in range(4):
        start = 40 + 5 * k
        for i in np.flatnonzero((t >= start) & (t < start + 5)):
            alpha = min((t[i] - start) / 1.0, 1.0)
            target[i] = waypoints[k] + alpha * (waypoints[k + 1] - waypoints[k])
    target[:, ~arm] = OPEN
    closed = ((t >= 20) & (t < 30)) | ((t >= 45) & (t < 50))
    target[np.ix_(closed, ~arm)] = 0.0
    return np.clip(target, lower, upper)


def tensor(value):
    import warp as wp

    return wp.to_torch(value) if isinstance(value, wp.array) else getattr(value, "torch", value)


def actuators(impl, profile):
    if impl == "port":
        from simscale.robot.openarm.openarm import calibrated_actuators

        return calibrated_actuators(PHYSICS_DT, CONTROL_DT, drive_profile=profile)
    # arena: the same actuator set as robots/calibrated/lab_config.py:42-59,76-82, from arena's own classes.
    from romoya_cooking_arena.robots.calibrated.actuator import CalibratedActuatorCfg
    from romoya_cooking_arena.robots.calibrated.lab_config import calibrated_grippers

    result = {
        f"{side}_arm": CalibratedActuatorCfg(
            side=side, physics_dt=PHYSICS_DT, control_dt=CONTROL_DT,
            joint_names_expr=[f"openarm_{side}_joint{index}" for index in range(1, 8)],
            actuator_effort_limit={f"openarm_{side}_joint[1-2]": 54.0, f"openarm_{side}_joint[3-4]": 28.0,
                                   f"openarm_{side}_joint[5-7]": 10.0},
            joint_effort_limit={f"openarm_{side}_joint[1-2]": 57.0, f"openarm_{side}_joint[3-4]": 31.0,
                                f"openarm_{side}_joint[5-7]": 11.0},
        )
        for side in ("left", "right")
    }
    result["grippers"] = calibrated_grippers()
    return result


def with_armature(actuators):
    """Each arm actuator, whichever impl, gets simscale's ``arm_armature``."""
    import yaml

    config = yaml.safe_load((Path(SIMSCALE_ROOT) / "simscale/configs/robot/openarm.yaml").read_text())
    values = config["articulations"]["robot"]["arm_armature"]
    for side in ("left", "right"):
        actuators[f"{side}_arm"].armature = {f"openarm_{side}_joint{i}": float(v) for i, v in enumerate(values, 1)}
    return actuators


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=("arena", "port"), required=True)
    parser.add_argument("--profile", default="vr-shoulder-kd30")
    parser.add_argument("--usd", default=ARENA_USD)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--armature", action="store_true", help="Add simscale's arm_armature to both arms")
    args = parser.parse_args()

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    sys.path[:0] = [SIMSCALE_ROOT, ARENA_SRC] if args.impl == "arena" else [SIMSCALE_ROOT]
    import importlib.metadata

    import torch
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_physx.physics import PhysxCfg

    from simscale.robot.openarm.openarm import openarm_articulation

    sim = SimulationContext(SimulationCfg(
        dt=PHYSICS_DT, device="cpu", use_fabric=False, physics=PhysxCfg(enable_enhanced_determinism=True),
        use_newton_actuators=False,  # the calibrated law runs through Lab's explicit actuator path
        enable_scene_query_support=True,
    ))
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.5)
    arm_actuators = actuators(args.impl, args.profile)
    scene_cfg.robot = openarm_articulation(args.usd, with_armature(arm_actuators) if args.armature else arm_actuators)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    robot = scene["robot"]
    if args.impl == "arena":
        from romoya_cooking_arena.robots.calibrated.vr_drive import apply_profile

        print("apply_profile:", apply_profile(robot, args.profile))
    names = list(robot.joint_names)
    limits = tensor(robot.data.joint_pos_limits)[0].cpu().numpy().astype(float)
    targets = trajectory(names, limits[:, 0], limits[:, 1], args.seconds)
    tcp = [robot.body_names.index(f"openarm_{side}_ee_tcp") for side in ("left", "right")]
    arm_streams = [robot.actuators[f"{side}_arm"].streams[0].response for side in ("left", "right")]
    kd = [r.kd.tolist() for r in arm_streams]
    armature = tensor(robot.root_view.get_dof_armatures())[0].cpu().numpy().astype(float)  # as PhysX holds it
    print("physx armature:", dict(zip(names, armature.round(6).tolist())))

    home = torch.as_tensor(targets[:1], dtype=torch.float32)
    robot.write_joint_position_to_sim_index(position=home)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(home))
    robot.set_joint_position_target_index(target=home)
    scene.reset()  # restarts the calibrated streams at home

    decimation = round(CONTROL_DT / PHYSICS_DT)
    q_phys = np.zeros((len(targets) * decimation, len(names)))
    q_ctrl, qd_ctrl, effort, pose = [], [], [], []
    start = time.perf_counter()
    for k, target in enumerate(targets):
        robot.set_joint_position_target_index(target=torch.as_tensor(target[None], dtype=torch.float32))
        for i in range(decimation):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(PHYSICS_DT)
            q_phys[k * decimation + i] = tensor(robot.data.joint_pos)[0].cpu().numpy()
        q_ctrl.append(tensor(robot.data.joint_pos)[0].cpu().numpy().copy())
        qd_ctrl.append(tensor(robot.data.joint_vel)[0].cpu().numpy().copy())
        effort.append(np.concatenate([robot.actuators[f"{s}_arm"].applied_effort[0].cpu().numpy() for s in ("left", "right")]))
        pose.append(tensor(robot.data.body_link_pose_w)[0, tcp].cpu().numpy().copy())
    wall = time.perf_counter() - start

    np.savez(
        args.output, names=np.array(names), targets=targets, q_phys=q_phys, q=np.array(q_ctrl),
        qd=np.array(qd_ctrl), effort=np.array(effort), tcp_pose=np.array(pose), kd=np.array(kd), armature=armature,
        arm_effort_names=np.array([n for s in ("left", "right") for n in robot.actuators[f"{s}_arm"].joint_names]),
        isaacsim=importlib.metadata.version("isaacsim"), impl=args.impl, profile=args.profile, wall_s=wall,
    )
    print(f"{args.impl}: {len(targets)} control steps in {wall:.1f} s wall; kd={kd}; "
          f"finite={np.isfinite(q_phys).all()} -> {args.output}")
    app.close()


if __name__ == "__main__":
    main()
