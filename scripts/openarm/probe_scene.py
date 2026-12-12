"""Phase 4: the calibrated OpenArm in PutPotOnCooktop with the real pot and cooktop assets.

One gate per run, through simscale's env path (``create_task_environment`` with
``robot: openarm``), so the workstation variant, mount, timing and pot offset come from config.

  hold     Hold home for --seconds. Finite joints, max deviation from home, every PhysX
           contact that touches the robot (penetration = negative separation), and the
           mount frame measured in the stage.
  reset    --resets Mimic resets with the task's +-1 deg initial joints. Each reset is
           followed by one control step that commands the measured (randomized) pose.
           Reports how far that step moves each arm joint and whether the calibrated
           controller's state matches the joints. --no-restart disables
           Robot.restart_actuators to show the behavior before the fix.

    OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python scripts/openarm/probe_scene.py --headless \
        --gate hold --output hold.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simscale.envs.launcher import add_simulation_args, launch_app

ASSETS = Path(__file__).resolve().parents[2] / "objects"
POT = ASSETS / "Pot_eval" / "cooking_pot_000000"
COOKTOP = ASSETS / "Cooktop_eval" / "induction_cooktop_000000"
ARENA_HOME = [0.0, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0]
ENV = "/World/envs/env_0"


def tensor(value):
    return getattr(value, "torch", value)


def contact_report(robot_prefix):
    """Contacts of the last physics step that involve the robot: per pair, min separation and total impulse."""
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    headers, data = get_physx_simulation_interface().get_contact_report()
    pairs = {}
    for header in headers:
        a = str(PhysicsSchemaTools.intToSdfPath(header.collider0))
        b = str(PhysicsSchemaTools.intToSdfPath(header.collider1))
        if robot_prefix not in a and robot_prefix not in b:
            continue
        if robot_prefix not in a:
            a, b = b, a
        points = data[header.contact_data_offset:header.contact_data_offset + header.num_contact_data]
        if not len(points):
            continue
        key = f"{a} | {b}"
        sep = min(float(p.separation) for p in points)
        impulse = sum(float(np.linalg.norm(p.impulse)) for p in points)
        old = pairs.get(key)
        pairs[key] = {"min_separation_m": sep if old is None else min(sep, old["min_separation_m"]),
                      "impulse_Ns": impulse if old is None else max(impulse, old["impulse_Ns"]),
                      "points": len(points)}
    return pairs


def merge_contacts(total, pairs):
    for key, value in pairs.items():
        old = total.get(key)
        if old is None:
            total[key] = dict(value, steps=1)
        else:
            old["min_separation_m"] = min(old["min_separation_m"], value["min_separation_m"])
            old["impulse_Ns"] = max(old["impulse_Ns"], value["impulse_Ns"])
            old["steps"] += 1


def measure_frame(env):
    """Measured mount: robot root and bodies in the world, the table's near edge and top from the stage."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = env.sim.stage
    robot = env.scene["robot"]
    pose = tensor(robot.data.body_link_pose_w)[0].cpu().numpy()
    names = list(robot.body_names)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    tiles = [p for p in Usd.PrimRange(stage.GetPrimAtPath(f"{ENV}/Workstation")) if "TableCoACD/" in str(p.GetPath())
             and p.HasAPI(UsdPhysics.CollisionAPI)]
    lo = np.min([np.array(cache.ComputeWorldBound(p).ComputeAlignedRange().GetMin()) for p in tiles], axis=0)
    hi = np.max([np.array(cache.ComputeWorldBound(p).ComputeAlignedRange().GetMax()) for p in tiles], axis=0)
    station = UsdGeom.Xformable(stage.GetPrimAtPath(f"{ENV}/Workstation")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    boundary = stage.GetPrimAtPath(f"{ENV}/Workstation/workstation/collisions/base_boundary")
    body = pose[names.index("openarm_body_link")]
    shoulder = pose[names.index("openarm_left_link1")]  # on the joint-1 axis, independent of q
    body_front = body[0] + 0.095  # openarm_body_link collision AABB max x in its own frame (design 2.4)
    return {
        "env_origin": tensor(env.scene.env_origins)[0].cpu().tolist(),
        "workstation_world_translation": list(station.ExtractTranslation()),
        "robot_root_pos_w": tensor(robot.data.root_pos_w)[0].cpu().tolist(),
        "robot_root_quat_w_xyzw": tensor(robot.data.root_quat_w)[0].cpu().tolist(),
        "body_link_pos_w": body[:3].tolist(),
        "left_link1_pos_w": shoulder[:3].tolist(),
        "table_collision_min": lo.tolist(), "table_collision_max": hi.tolist(),
        "body_front_x": float(body_front), "gap_body_front_to_table_edge_m": float(lo[0] - body_front),
        "shoulder_above_table_top_m": float(shoulder[2] - hi[2]),
        "base_boundary_active": bool(boundary.IsValid() and boundary.IsActive()),
    }


def home_action(env):
    import torch

    spec = env.robot.spec
    return env.robot.layout.join({m.name: (torch.tensor([m.home], dtype=torch.float32),
                                           torch.tensor([m.gripper.open], dtype=torch.float32))
                                  for m in spec.manipulators}, like=torch.zeros(1))


def arm_q(env):
    return {name: arm.arm_joint_pos()[0].cpu().numpy().astype(float) for name, arm in env.robot.arms.items()}


def gate_hold(env, args):
    env.reset()
    report = {"frame": measure_frame(env)}
    spec = env.robot.spec
    homes = {m.name: np.array(m.home) for m in spec.manipulators}
    action = home_action(env)
    steps = round(args.seconds / env.step_dt)
    deviations, contacts, finite = [], {}, True
    for _ in range(steps):
        env.step(action)
        q = arm_q(env)
        finite &= all(np.isfinite(v).all() for v in q.values())
        deviations.append({name: np.abs(q[name] - homes[name]) for name in q})
        merge_contacts(contacts, contact_report(f"{ENV}/Robot"))
    per_joint = {name: np.max([d[name] for d in deviations], axis=0) for name in homes}
    report.update({
        "seconds": steps * env.step_dt, "steps": steps, "home": {k: v.tolist() for k, v in homes.items()},
        "finite": bool(finite),
        "max_abs_dev_from_home_rad": float(max(v.max() for v in per_joint.values())),
        "per_joint_max_abs_dev_rad": {k: v.round(6).tolist() for k, v in per_joint.items()},
        "final_q": {k: v.round(6).tolist() for k, v in arm_q(env).items()},
        "robot_contacts": contacts,
        "pot_pos_w": tensor(env.scene["pot"].data.root_pos_w)[0].cpu().tolist(),
    })
    workstation = {k: v for k, v in contacts.items() if "/Workstation" in k or "ground" in k.lower()}
    report["workstation_contacts"] = len(workstation)
    report["max_penetration_m"] = max([0.0] + [-v["min_separation_m"] for v in contacts.values()])
    report["pass"] = bool(finite and report["max_abs_dev_from_home_rad"] < 0.02 and not workstation)
    return report


def actuator_state(env):
    """Each calibrated arm's controller endpoint and target, in arm-joint order."""
    robot = env.scene["robot"]
    out = {}
    for name, actuator in robot.actuators.items():
        if hasattr(actuator, "streams"):
            stream = actuator.streams[0]
            out[actuator.cfg.side] = {"previous_endpoint": stream.previous_endpoint.copy(), "target": stream.target.copy(),
                                     "tick": stream.tick}
    return out


def gate_reset(env, args):
    rows = []
    sides = {m.name: m.side for m in env.robot.spec.manipulators}
    for i in range(args.resets):
        env.reset()
        q0 = arm_q(env)
        state = actuator_state(env)
        homes = {m.name: np.array(m.home) for m in env.robot.spec.manipulators}
        action = env.robot.measured_action()
        env.step(action)
        q1 = arm_q(env)
        row = {"reset": i}
        for name in q0:
            side = sides[name]
            row[name] = {
                "randomization_rad": float(np.abs(q0[name] - homes[name]).max()),
                "first_step_change_rad": float(np.abs(q1[name] - q0[name]).max()),
                "controller_endpoint_minus_q0_rad": float(np.abs(state[side]["previous_endpoint"] - q0[name]).max()),
                "controller_target_minus_q0_rad": float(np.abs(state[side]["target"] - q0[name]).max()),
                "controller_tick": state[side]["tick"],
            }
        rows.append(row)
    names = list(sides)
    worst = max(r[n]["first_step_change_rad"] for r in rows for n in names)
    return {
        "restart_actuators": not args.no_restart, "resets": len(rows),
        "max_first_step_change_rad": worst,
        "median_first_step_change_rad": float(np.median([r[n]["first_step_change_rad"] for r in rows for n in names])),
        "max_randomization_rad": max(r[n]["randomization_rad"] for r in rows for n in names),
        "max_controller_endpoint_minus_q0_rad": max(r[n]["controller_endpoint_minus_q0_rad"] for r in rows for n in names),
        "pass": bool(worst <= 0.005),
        "rows": rows,
    }


def root_pose(env, name, slot=0):
    """World pose (4x4) of scene entity ``name`` in env ``slot``."""
    from pot_grasps import pose_matrix

    data = env.scene[name].data
    return pose_matrix(tensor(data.root_pos_w)[slot].cpu().numpy(), tensor(data.root_quat_w)[slot].cpu().numpy())


def robot_root(env, slot=0):
    return root_pose(env, "robot", slot)


def pot_pose(env, slot=0):
    return root_pose(env, "pot", slot)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate", required=True, choices=("hold", "reset"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--home", choices=("spec", "arena"), default="spec",
                        help="arena: override home with arena's (0, 0, 0, pi/2, 0, 0, 0)")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--resets", type=int, default=20)
    parser.add_argument("--no-restart", action="store_true", help="reset gate: disable Robot.restart_actuators")
    parser.add_argument("--seed", type=int, default=0)
    add_simulation_args(parser)
    args = parser.parse_args()

    task, mode = {"reset": ("PutPotOnCooktop-Mimic-v0", "mimicgen")}.get(args.gate, ("PutPotOnCooktop-v0", "teleoperation"))
    robot = {"name": "openarm"}
    if args.home == "arena":
        robot["manipulators"] = {"left_arm": {"home": ARENA_HOME}, "right_arm": {"home": ARENA_HOME}}
    overrides = {"robot": robot}

    from simscale.configs import resolve_device

    args.device = resolve_device(task, mode, None, overrides)
    session = launch_app(args)

    import torch

    from simscale.robot.robot import Robot
    from simscale.utils.task_creation import create_task_environment

    if args.no_restart:
        Robot.restart_actuators = lambda self, env_ids=None: None
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    env = create_task_environment(task, {"pot": str(POT), "cooktop": str(COOKTOP)}, mode=mode, device=args.device,
                                  num_envs=1, config_overrides=overrides, enable_gripper_grasp_clamp=True,
                                  enable_grasp_ray_viz=False, seed=args.seed)
    report = {"gate": args.gate, "task": task, "mode": mode, "robot": env.robot.spec.name,
              "home_override": args.home, "physics_dt": env.physics_dt, "step_dt": env.step_dt,
              "device": str(env.device), "use_newton_actuators": env.cfg.sim.use_newton_actuators,
              "workstation_usd": env.cfg.scene.workstation.spawn.usd_path,
              "action_dim": env.action_manager.total_action_dim}
    report.update({"hold": gate_hold, "reset": gate_reset}[args.gate](env, args))
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print("RESULT", json.dumps({k: v for k, v in report.items() if k not in ("rows", "trace", "robot_contacts")},
                               default=float))
    env.close()
    session.close()


if __name__ == "__main__":
    main()
