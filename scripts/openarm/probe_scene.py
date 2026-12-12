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
  reach    --samples pot resets drawn by the task's randomization. For each, offline IK
           for the YAM demos' handle grasps mapped to the OpenArm TCP, then the solution is
           written into PhysX and the simulated TCP is compared with the target.
  contact  --arm (one arm or both): scripted joint targets to the pot handle grasp(s) at the
           pot's nominal pose, close, check grasp detection with the pad check, lift, hold 2 s.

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


def write_arm_joints(env, solutions):
    """Write arm joint positions (by manipulator name) into PhysX and refresh the body poses."""
    import torch

    robot = env.scene["robot"]
    q = tensor(robot.data.joint_pos).clone()
    for name, values in solutions.items():
        q[0, env.robot.arm(name).arm_joint_ids] = torch.as_tensor(values, dtype=q.dtype)
    robot.write_joint_position_to_sim_index(position=q)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
    env.sim.forward()
    env.scene.update(0.0)


def gate_reach(env, args):
    from pot_grasps import ArmIK, demo_grasps, pose_error, pose_matrix, yam_to_tcp, yaw_of
    from usd_fk import UsdChain

    spec = env.robot.spec
    usd = env.scene["robot"].cfg.spawn.usd_path
    chain = UsdChain(usd)
    root = robot_root(env)
    arms = {m.name: ArmIK(chain, m.side, root) for m in spec.manipulators}
    demos = demo_grasps(args.demos)
    samples = []
    for _ in range(args.samples):
        env.reset()
        samples.append(pot_pose(env))
    nominal = np.array(env.scene["pot"].cfg.init_state.pos)
    rows = []
    for k, pot in enumerate(samples):
        row = {"sample": k, "pot_xy": pot[:2, 3].round(4).tolist(), "pot_yaw_deg": round(math.degrees(yaw_of(pot)), 2),
               "demos": []}
        for demo in demos:
            result, solutions = {"demo": f"{demo['file']}#{demo['episode']}"}, {}
            for name, arm in arms.items():
                side = spec.manipulator(name).side
                targets = yam_to_tcp(pot @ demo[side])
                best = min(((arm.solve(t, arm.seeds()), t) for t in targets), key=lambda z: z[0][1] + 0.1 * z[0][2])
                (q, pos_err, rot_err), target = best
                solutions[name] = q
                result[name] = {"ik_pos_err_m": pos_err, "ik_rot_err_rad": rot_err, "q": q.round(4).tolist(),
                                "target": target.tolist()}
            # PhysX FK of the IK solution: the reachability verdict uses the simulated TCP.
            write_arm_joints(env, solutions)
            for name, arm in env.robot.arms.items():
                pose = arm.eef_pose_w()[0].cpu().numpy()
                sim = pose_matrix(pose[:3], pose[3:7])
                target = np.array(result[name].pop("target"))
                pos_err, rot_err = pose_error(sim, target)
                fk_gap = pose_error(sim, arms[name].fk(np.array(result[name]["q"])))
                result[name].update(sim_pos_err_m=pos_err, sim_rot_err_rad=rot_err,
                                    physx_vs_usd_fk_m=fk_gap[0],
                                    reachable=bool(pos_err < 0.01 and rot_err < 0.1))
            result["both"] = all(result[name]["reachable"] for name in arms)
            row["demos"].append(result)
        row["any_demo_both"] = any(d["both"] for d in row["demos"])
        rows.append(row)

    def fraction(pred):
        values = [pred(d) for r in rows for d in r["demos"]]
        return sum(values) / len(values)

    report = {
        "samples": len(rows), "demos": [f"{d['file']}#{d['episode']}" for d in demos],
        "pot_nominal_pos": nominal.tolist(),
        "pot_x_range": [min(r["pot_xy"][0] for r in rows), max(r["pot_xy"][0] for r in rows)],
        "pot_y_range": [min(r["pot_xy"][1] for r in rows), max(r["pot_xy"][1] for r in rows)],
        "pot_yaw_range_deg": [min(r["pot_yaw_deg"] for r in rows), max(r["pot_yaw_deg"] for r in rows)],
        "criterion": "simulated TCP within 1 cm and 0.1 rad of the mapped grasp",
        "max_physx_vs_usd_fk_m": max(d[n]["physx_vs_usd_fk_m"] for r in rows for d in r["demos"] for n in arms),
    }
    for name in arms:
        report[f"{name}_reachable_fraction"] = fraction(lambda d: d[name]["reachable"])
    report["both_reachable_fraction"] = fraction(lambda d: d["both"])
    report["samples_with_a_fully_reachable_demo"] = sum(r["any_demo_both"] for r in rows) / len(rows)
    report["rows"] = rows
    return report


def interpolate(a, b, steps):
    return [a + (b - a) * (k + 1) / steps for k in range(steps)]


def gate_contact(env, args):
    """Grasp the pot at its nominal pose with ``--arm`` (one manipulator, or both), lift, hold."""
    import torch

    from pot_grasps import ArmIK, demo_grasps, pose_error, pose_matrix, yam_to_tcp
    from usd_fk import UsdChain

    env.reset()
    spec, layout = env.robot.spec, env.robot.layout
    names = spec.arm_names if args.arm == "both" else [args.arm]
    chain = UsdChain(env.scene["robot"].cfg.spawn.usd_path)
    root = robot_root(env)
    rest = pot_pose(env)
    demo = demo_grasps(args.demos)[args.demo]
    plans = {}
    for name in names:
        manipulator = spec.manipulator(name)
        ik = ArmIK(chain, manipulator.side, root)
        candidates = [ik.solve(t, ik.seeds()) + (t,) for t in yam_to_tcp(rest @ demo[manipulator.side])]
        q_grasp, pos_err, rot_err, grasp = min(candidates, key=lambda z: z[1] + 0.1 * z[2])

        def tcp_at(back, lift=0.0, grasp=grasp):
            T = grasp.copy()
            T[:3, 3] = grasp[:3, 3] - grasp[:3, 2] * back + np.array([0.0, 0.0, lift])
            return T

        # Home (above the table) to a pre-grasp 8 cm back along the approach in joint space,
        # a straight approach, and after closing a straight lift, all by offline IK.
        q_pre, *_ = ik.solve(tcp_at(0.08), [q_grasp])
        approach, q = interpolate(np.array(manipulator.home, float), q_pre, 80), q_pre
        for k in range(1, 21):
            q, *_ = ik.solve(tcp_at(0.08 * (1 - k / 20)), [q])
            approach.append(q)
        lift, q = [], q_grasp
        for k in range(1, 61):
            q, *_ = ik.solve(tcp_at(0.0, args.lift * k / 60), [q])
            lift.append(q)
        plans[name] = {"ik": ik, "grasp": grasp, "q_grasp": q_grasp, "ik_err": (pos_err, rot_err),
                       "approach": approach, "lift": lift}

    action = home_action(env)
    trace = {"phase": [], "pot_z": [], "pot_tilt_rad": [],
             **{f"{n}_{k}": [] for n in names for k in ("grasping", "force_only", "tcp_err", "pot_in_tcp", "gripper")}}
    contacts = {}

    def step(targets, closure, phase):
        a = action.clone()
        for name, q in targets.items():
            a[0, layout.arm_slice(name)] = torch.as_tensor(q, dtype=torch.float32)
            a[0, layout.gripper_index(name)] = spec.manipulator(name).gripper.position(closure)
        env.step(a)
        P = pot_pose(env)
        trace["phase"].append(phase)
        trace["pot_z"].append(float(P[2, 3]))
        trace["pot_tilt_rad"].append(float(math.acos(min(1.0, P[2, 2]))))
        for name, q in targets.items():
            arm = env.robot.arm(name)
            tcp = arm.eef_pose_w()[0].cpu().numpy()
            T = pose_matrix(tcp[:3], tcp[3:7])
            trace[f"{name}_grasping"].append(bool(arm.is_grasping("pot")[0]))
            trace[f"{name}_force_only"].append(all(bool(f.is_touching("pot", 0.1, torch.tensor([0]))[0])
                                                   for f in arm.end_effector.fingers))
            trace[f"{name}_tcp_err"].append(pose_error(T, plans[name]["ik"].fk(q)))
            trace[f"{name}_pot_in_tcp"].append((np.linalg.inv(T) @ P)[:3, 3].tolist())
            trace[f"{name}_gripper"].append(float(arm.gripper_pos()[0]))
        merge_contacts(contacts, contact_report(f"{ENV}/Robot"))

    homes = {n: spec.manipulator(n).home for n in names}
    for _ in range(20):
        step(homes, 0.0, "settle")
    for k in range(len(plans[names[0]]["approach"])):
        step({n: plans[n]["approach"][k] for n in names}, 0.0, "approach")
    grasps = {n: plans[n]["q_grasp"] for n in names}
    for _ in range(20):
        step(grasps, 0.0, "align")
    for k in range(40):
        step(grasps, min(1.0, (k + 1) / 20), "close")
    closed = len(trace["phase"]) - 1
    for k in range(60):
        step({n: plans[n]["lift"][k] for n in names}, 1.0, "lift")
    hold_start = len(trace["phase"])
    for _ in range(round(2.0 / env.step_dt)):
        step({n: plans[n]["lift"][-1] for n in names}, 1.0, "hold")

    rise = np.array(trace["pot_z"]) - float(np.median(trace["pot_z"][:20]))
    hold = slice(hold_start, None)
    report = {"arms": names, "demo": f"{demo['file']}#{demo['episode']}", "pot_rest_pose": rest.round(4).tolist(),
              "lift_command_m": args.lift,
              "pot_rise_at_hold_start_m": float(rise[hold_start]), "min_pot_rise_during_hold_m": float(rise[hold].min()),
              "pot_tilt_at_end_rad": trace["pot_tilt_rad"][-1],
              "robot_workstation_contacts": {k: v for k, v in contacts.items() if "/Workstation" in k},
              "robot_contacts": contacts}
    ok = rise[hold].min() >= 0.03
    for name in names:
        pot_in_tcp = np.array(trace[f"{name}_pot_in_tcp"])
        slip = float(np.linalg.norm(pot_in_tcp[-1] - pot_in_tcp[hold_start]))
        detected = trace[f"{name}_grasping"][closed]
        report[name] = {
            "q_grasp": plans[name]["q_grasp"].round(4).tolist(), "ik_err": plans[name]["ik_err"],
            "tcp_err_at_grasp": trace[f"{name}_tcp_err"][closed],
            "gripper_closed_on_handle_m": trace[f"{name}_gripper"][closed],
            "grasp_detected_with_pad_check": detected,
            "grasp_detected_force_only": trace[f"{name}_force_only"][closed],
            "grasp_held_through_hold": all(trace[f"{name}_grasping"][hold]),
            "slip_during_hold_m": slip,
            "slip_from_close_to_end_m": float(np.linalg.norm(pot_in_tcp[-1] - pot_in_tcp[closed])),
        }
        ok &= detected and slip <= 0.005
    report["pass"] = bool(ok)
    report["trace"] = trace
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate", required=True, choices=("hold", "reset", "reach", "contact"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--home", choices=("spec", "arena"), default="spec",
                        help="arena: override home with arena's (0, 0, 0, pi/2, 0, 0, 0)")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--resets", type=int, default=20)
    parser.add_argument("--no-restart", action="store_true", help="reset gate: disable Robot.restart_actuators")
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--demos", default="pot_000000.npz", help="glob of YAM pot demos (pot asset 000000 is loaded)")
    parser.add_argument("--arm", default="left_arm", help="left_arm, right_arm or both")
    parser.add_argument("--demo", type=int, default=0)
    parser.add_argument("--lift", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=0)
    add_simulation_args(parser)
    args = parser.parse_args()

    task, mode = {"reset": ("PutPotOnCooktop-Mimic-v0", "mimicgen")}.get(args.gate, ("PutPotOnCooktop-v0", "teleoperation"))
    robot = {"name": "openarm"}
    if args.home == "arena":
        robot["manipulators"] = {"left_arm": {"home": ARENA_HOME}, "right_arm": {"home": ARENA_HOME}}
    if args.gate == "contact":
        robot["grasp"] = {"check_pad": True}  # the pot task turns the pad check off; this gate needs it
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
    kwargs = {}
    if args.gate == "contact":  # the pot rests at its nominal pose
        kwargs["objects_randomization"] = {"pot": {"position_range": (0.0, 0.0), "orientation_range": 0.0}}
    env = create_task_environment(task, {"pot": str(POT), "cooktop": str(COOKTOP)}, mode=mode, device=args.device,
                                  num_envs=1, config_overrides=overrides, enable_gripper_grasp_clamp=True,
                                  enable_grasp_ray_viz=False, seed=args.seed, **kwargs)
    report = {"gate": args.gate, "task": task, "mode": mode, "robot": env.robot.spec.name,
              "home_override": args.home, "physics_dt": env.physics_dt, "step_dt": env.step_dt,
              "device": str(env.device), "use_newton_actuators": env.cfg.sim.use_newton_actuators,
              "workstation_usd": env.cfg.scene.workstation.spawn.usd_path,
              "action_dim": env.action_manager.total_action_dim}
    report.update({"hold": gate_hold, "reset": gate_reset, "reach": gate_reach, "contact": gate_contact}[args.gate](env, args))
    args.output.write_text(json.dumps(report, indent=1, default=float))
    print("RESULT", json.dumps({k: v for k, v in report.items() if k not in ("rows", "trace", "robot_contacts")},
                               default=float))
    env.close()
    session.close()


if __name__ == "__main__":
    main()
