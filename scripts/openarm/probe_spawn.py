"""Phase 1: spawn the calibrated OpenArm alone in simscale's Isaac Sim and check it.

Checks: one articulation, 14 revolute + 4 prismatic joints, PhysX joint order,
limits against the USD and the design doc's table, a 10 s home hold under
gravity with the upstream implicit PD (400/80 N m/rad) at 120 Hz, and world FK of
both ``ee_tcp`` bodies against USD-built FK over random in-limit configurations.

    .venv/bin/python scripts/openarm/probe_spawn.py --output /tmp/phase1.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ARENA_USD = str(Path.home() / "Romoya/romoya-issac-arena/outputs/calibrated-openarm-v4-download/robot.usdc")
MOUNT = (0.173, 0.0, 0.35)
# Design doc section 2.2, radians (metres for fingers), rounded to 4 decimals there.
DOC_LIMITS = {
    "left": [(-3.4907, 1.3963), (-3.3161, 0.1745)],
    "right": [(-1.3963, 3.4907), (-0.1745, 3.3161)],
    "shared": [(-1.5708, 1.5708), (0.0, 2.4435), (-1.5708, 1.5708), (-0.7854, 0.7854), (-1.5708, 1.5708)],
    "finger": (0.0, 0.0472),
}


def doc_limits(name):
    side = "left" if "_left_" in name else "right"
    if "finger" in name:
        return DOC_LIMITS["finger"]
    index = int(name[-1])
    return DOC_LIMITS[side][index - 1] if index <= 2 else DOC_LIMITS["shared"][index - 3]


def tensor(value):
    import warp as wp

    return wp.to_torch(value) if isinstance(value, wp.array) else getattr(value, "torch", value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", default=ARENA_USD)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", type=int, default=200)
    parser.add_argument("--hold_s", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from pxr import UsdPhysics
    from scipy.spatial.transform import Rotation

    from simscale.robot.openarm.openarm import FINGER_OPEN, HOME, calibrated_actuators, openarm_articulation
    from usd_fk import UsdChain

    dt = 1 / 120
    sim = SimulationContext(SimulationCfg(dt=dt, device="cpu"))
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.5)
    # Upstream OpenArm implicit PD (400/80 N m/rad; arena robots/openarm/lab_config.py) and arena's
    # calibrated grippers. The USD's own 400/80 drives are per degree, i.e. 22918/4584 N m/rad.
    arms = ImplicitActuatorCfg(
        joint_names_expr=["openarm_(left|right)_joint[1-7]"],
        joint_velocity_limit={"openarm_(left|right)_joint[1-4]": 2.175, "openarm_(left|right)_joint[5-7]": 2.61},
        joint_effort_limit={"openarm_(left|right)_joint[1-2]": 40.0, "openarm_(left|right)_joint[3-4]": 27.0,
                          "openarm_(left|right)_joint[5-7]": 7.0},
        stiffness=400.0,
        damping=80.0,
    )
    grippers = calibrated_actuators()["grippers"]
    scene_cfg.robot = openarm_articulation(args.usd, {"arms": arms, "grippers": grippers}, pos=MOUNT)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    robot = scene["robot"]
    chain = UsdChain(args.usd)
    report = {"usd": args.usd, "physics_dt": dt, "mount": MOUNT}

    # 1. Articulation and joint inventory.
    stage = sim.stage
    roots = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    names = list(robot.joint_names)
    types = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint) and prim.GetPath().pathString.startswith("/World/envs/env_0/Robot"):
            types[prim.GetName()] = prim.GetTypeName()
    revolute = [n for n in names if types[n] == "PhysicsRevoluteJoint"]
    prismatic = [n for n in names if types[n] == "PhysicsPrismaticJoint"]
    authored = [j["name"] for j in chain.authored]
    report["articulation_roots"] = roots
    report["physx_articulation_count"] = int(robot.root_view.count)
    report["joint_names_physx_order"] = names
    report["joint_names_usd_order"] = authored
    report["physx_order_equals_usd_order"] = names == authored
    report["revolute"] = len(revolute)
    report["prismatic"] = len(prismatic)
    inventory_ok = (
        len(roots) == 1 and robot.root_view.count == 1 and len(revolute) == 14 and len(prismatic) == 4
        and len(names) == 18 and sorted(names) == sorted(authored)
    )

    # 2. Limits: sim vs USD-authored (exact) and vs the doc's 4-decimal table.
    sim_limits = tensor(robot.data.joint_pos_limits)[0].cpu().numpy()
    usd_limits = {j["name"]: j["limits"] for j in chain.authored}
    limit_rows = []
    for i, name in enumerate(names):
        usd = np.array(usd_limits[name])
        doc = np.array(doc_limits(name))
        limit_rows.append({
            "joint": name, "sim": sim_limits[i].tolist(),
            "abs_err_vs_usd": float(np.abs(sim_limits[i] - usd).max()),
            "abs_err_vs_doc": float(np.abs(sim_limits[i] - doc).max()),
        })
    report["limits"] = limit_rows
    limits_ok = all(r["abs_err_vs_usd"] < 1e-5 and r["abs_err_vs_doc"] < 1e-4 for r in limit_rows)

    # 3. Home hold under gravity.
    home = torch.zeros(1, len(names))
    for i, name in enumerate(names):
        if "finger" in name:
            home[0, i] = FINGER_OPEN
        else:
            home[0, i] = HOME[int(name[-1]) - 1]
    robot.write_joint_position_to_sim_index(position=home)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(home))
    robot.set_joint_position_target_index(target=home)
    robot.set_joint_velocity_target_index(target=torch.zeros_like(home))
    scene.write_data_to_sim()
    trace = []
    for _ in range(round(args.hold_s / dt)):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)
        trace.append(tensor(robot.data.joint_pos)[0].cpu().numpy().copy())
    trace = np.array(trace)
    deviation = trace - home[0].numpy()
    report["hold"] = {
        "seconds": args.hold_s,
        "per_joint": {
            name: {
                "max_abs_dev": float(np.abs(deviation[:, i]).max()),
                "final_dev": float(deviation[-1, i]),
                "drift_last_5s": float(trace[-1, i] - trace[len(trace) // 2, i]),
            }
            for i, name in enumerate(names)
        },
        "finite": bool(np.isfinite(trace).all()),
    }

    # 4. World FK of both TCPs vs USD-built FK.
    tcp = {side: robot.body_names.index(f"openarm_{side}_ee_tcp") for side in ("left", "right")}
    world_root = np.eye(4)
    world_root[:3, 3] = MOUNT
    lower, upper = sim_limits[:, 0], sim_limits[:, 1]
    rng = np.random.default_rng(args.seed)
    pos_err, rot_err = [], []
    for k in range(args.configs + 1):
        q = home[0].numpy() if k == 0 else rng.uniform(lower, upper)
        qt = torch.as_tensor(q, dtype=torch.float32)[None]
        robot.write_joint_position_to_sim_index(position=qt)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(qt))
        sim.forward()
        scene.update(0.0)
        pose = tensor(robot.data.body_link_pose_w)[0].cpu().numpy()
        qmap = dict(zip(names, qt[0].double().numpy()))
        for side, body in tcp.items():
            expected = world_root @ chain.fk(f"openarm_{side}_ee_tcp", qmap)
            actual_rot = Rotation.from_quat(pose[body, 3:7])  # Isaac Lab 3 quaternions are xyzw.
            pos_err.append(float(np.linalg.norm(pose[body, :3] - expected[:3, 3])))
            rot_err.append(float(np.degrees((actual_rot.inv() * Rotation.from_matrix(expected[:3, :3])).magnitude())))
        if k == 0:
            report["home_tcp_world"] = {side: pose[body, :3].tolist() for side, body in tcp.items()}
    report["fk"] = {
        "configs": args.configs, "samples": len(pos_err),
        "max_pos_err_m": max(pos_err), "max_rot_err_deg": max(rot_err),
        "p99_pos_err_m": float(np.percentile(pos_err, 99)),
    }
    fk_ok = max(pos_err) < 1e-3 and max(rot_err) < 0.5

    report["gates"] = {"inventory": inventory_ok, "limits": limits_ok, "fk": fk_ok}
    args.output.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("articulation_roots", "physx_articulation_count", "revolute",
                                               "prismatic", "physx_order_equals_usd_order", "fk", "gates")}, indent=1))
    app.close()


if __name__ == "__main__":
    main()
