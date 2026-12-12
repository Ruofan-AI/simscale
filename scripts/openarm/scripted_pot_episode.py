"""Phase 5: scripted two-hand PutPotOnCooktop episodes on the OpenArm, recorded like teleoperation.

Each episode resets the task with its own pot and cooktop randomization, then drives both
arms from the home pose: the left arm approaches and grasps a pot handle, then the right
arm does the same (the order the Mimic subtask signals expect), both lift the pot, carry
it over the cooktop, lower it, open, and back away. The handle grasps are the YAM demo
grasps mapped onto the OpenArm TCP (``pot_grasps``); the demo whose grasps stay reachable
along the whole carry is used.

Every TCP target is solved by offline IK on the USD chain. The calibrated arms sag under
gravity and the pot's load, and the two arms sag differently. While both hold the pot that
difference tilts it and rotates a handle inside its jaws, so each TCP target carries an
integral correction that drives the measured TCP onto the target (frozen while the
fingers close or open).

Episodes go through ``TeleopManagerWrapper``, the recorder ``launch_follower.py`` uses.
Successful episodes are saved to ``<output_dir>/<output_name>.hdf5``; failed ones are
discarded and reported with their cause.

    OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python scripts/openarm/scripted_pot_episode.py --headless \
        --episodes 5 --output_dir /tmp/pot --output_name openarm_pot --report report.json
"""

import argparse
import json
import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simscale.envs.launcher import add_simulation_args, launch_app

ASSETS = Path(__file__).resolve().parents[2] / "objects"
TASK = "PutPotOnCooktop-v0"

# Motion geometry (m, rad) and the TCP servo.
PREGRASP_BACK = 0.08      # pre-grasp TCP offset back along the approach
# The joint-space reach from home ends this far above the pre-grasp. At 0.10 m its swing
# brushed a finger on the pot (Phase 5); a Cartesian reach instead left the local IK
# stuck in the home posture's branch.
ABOVE_PREGRASP = 0.18
LIFT = 0.13               # pot rise: its bottom clears the cooktop top by > 5 cm (pot_ready)
PLACE_CLEARANCE = 0.005   # pot released this far above its resting height on the cooktop
RETREAT_BACK, RETREAT_UP = 0.08, 0.05
APPROACH_CLOSURE = 0.5    # jaws half open (4.7 cm gap) while reaching the handle
PLACE_YAWS = np.radians([0, -20, 20, -40, 40, -60, 60])
PLACE_SHIFTS = [(0.0, 0.0), (-0.05, 0.0), (0.0, 0.05), (-0.05, 0.05), (0.0, -0.05), (-0.05, -0.05)]
SERVO_GAIN = 0.1          # per control step
SERVO_LAG = 3             # compare with the target commanded this many steps earlier (arm response delay)
SERVO_LIMIT = (0.04, 0.15)  # position (m), rotation (rad)


@dataclass
class Command:
    """One arm's command for one control step.

    ``joints`` is a joint target, or None when ``pose`` (a 4x4 TCP target in the world)
    is solved online. ``closure`` is 0 open .. 1 closed. ``servo`` updates the TCP
    correction from this step's error.
    """

    closure: float
    pose: np.ndarray | None = None
    joints: np.ndarray | None = None
    servo: bool = True


class Servo:
    """Integral TCP correction for one arm, so the measured TCP settles on the target.

    The correction is a world-frame translation and rotation applied to each target. It
    integrates the error against the target commanded ``SERVO_LAG`` steps earlier, which
    leaves out the arm's response delay and keeps only the sag under gravity and load.
    """

    def __init__(self):
        self.pos, self.rot = np.zeros(3), np.zeros(3)
        self.history = deque(maxlen=SERVO_LAG + 1)

    def apply(self, target):
        out = target.copy()
        out[:3, :3] = Rotation.from_rotvec(self.rot).as_matrix() @ target[:3, :3]
        out[:3, 3] = target[:3, 3] + self.pos
        return out

    def command(self, target):
        self.history.append(target)
        return self.apply(target)

    def update(self, measured, integrate):
        """Integrate the lagged error; return the position error against the latest target."""
        reference = self.history[0]
        if integrate:
            self.pos = np.clip(self.pos + SERVO_GAIN * (reference[:3, 3] - measured[:3, 3]),
                               -SERVO_LIMIT[0], SERVO_LIMIT[0])
            error = Rotation.from_matrix(reference[:3, :3] @ measured[:3, :3].T).as_rotvec()
            rot = self.rot + SERVO_GAIN * error
            self.rot = rot * min(1.0, SERVO_LIMIT[1] / max(np.linalg.norm(rot), 1e-12))
        return float(np.linalg.norm(self.history[-1][:3, 3] - measured[:3, 3]))

    def rebase(self, target, commanded):
        """Retarget without moving the arm: choose the correction so ``apply(target) == commanded``."""
        self.pos = commanded[:3, 3] - target[:3, 3]
        self.rot = Rotation.from_matrix(commanded[:3, :3] @ target[:3, :3].T).as_rotvec()
        self.history.clear()


def smooth(s):
    return s * s * (3.0 - 2.0 * s)


def back_along_approach(T, back, up=0.0):
    out = T.copy()
    out[:3, 3] = T[:3, 3] - T[:3, 2] * back + np.array([0.0, 0.0, up])
    return out


def interpolate_pose(A, B, s):
    out = np.eye(4)
    out[:3, :3] = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))(s).as_matrix()
    out[:3, 3] = A[:3, 3] + (B[:3, 3] - A[:3, 3]) * s
    return out


def yaw_rotation(yaw):
    return Rotation.from_euler("z", yaw).as_matrix()


class Plan:
    """One episode's motion from the live pot and cooktop poses.

    The handle grasps come from the YAM demos; the demo, jaw roll and the pot's place
    pose on the cooktop (yaw and a small shift) are chosen so every carry waypoint stays
    reachable. When both grippers have closed, ``begin_carry`` re-expresses each grasp
    from the measured TCP and pot poses, so the carried targets agree with the actual
    grasp and the two arms do not pull against each other through the pot.
    """

    def __init__(self, env, chain, demos, slot=0):
        from probe_scene import pot_pose, robot_root
        from pot_grasps import ArmIK, pose_matrix, yam_to_tcp

        from simscale.utils.assets import load_asset_size

        self.dt = env.step_dt
        spec = env.robot.spec
        self.names = [m.name for m in spec.manipulators]  # left first
        self.homes = {m.name: np.array(m.home, float) for m in spec.manipulators}
        root = robot_root(env, slot)
        self.ik = {m.name: ArmIK(chain, m.side, root) for m in spec.manipulators}
        sides = {m.name: m.side for m in spec.manipulators}

        pot = pot_pose(env, slot)
        cooktop_pose = env.scene["cooktop"].data.root_pose_w.torch[slot].cpu().numpy()
        cooktop = pose_matrix(cooktop_pose[:3], cooktop_pose[3:7])
        pot_size = load_asset_size(str(Path(env.cfg.scene.pot.spawn.usd_path).parent))
        cooktop_size = load_asset_size(str(Path(env.cfg.scene.cooktop.spawn.usd_path).parent))
        place_z = cooktop[2, 3] + cooktop_size["size"]["z"] / 2 + pot_size["size"]["z"] / 2 + PLACE_CLEARANCE
        self.initial = self.rest = pot

        # Demo, jaw roll and place pose: the combination whose grasps stay reachable from
        # rest to lifted to placed on the cooktop.
        rest_yaw = math.atan2(pot[1, 0], pot[0, 0])
        best = None
        for demo in demos:
            choice, grasp_error = {}, 0.0
            for name in self.names:
                ik = self.ik[name]
                options = []
                for grasp in yam_to_tcp(pot @ demo[sides[name]]):
                    q, pos_err, rot_err = ik.solve(grasp, ik.seeds())
                    q_lift, p, r = ik.track(self.lifted(pot) @ np.linalg.inv(pot) @ grasp, q, iterations=30)
                    options.append((max(pos_err + 0.1 * rot_err, p + 0.1 * r), grasp, q, q_lift))
                err, grasp, q, q_lift = min(options, key=lambda o: o[0])
                choice[name] = (grasp, q, q_lift, np.linalg.inv(pot) @ grasp)
                grasp_error = max(grasp_error, err)
            place_error, placed = self.choose_place(pot, cooktop, place_z, rest_yaw, choice)
            key = (round(max(grasp_error, place_error), 3), grasp_error)
            if best is None or key < best[0]:
                best = (key, f"{demo['file']}#{demo['episode']}", choice, placed)
        (self.reach_error, _), self.demo, choice, self.placed = best
        self.grasp = {name: choice[name][0] for name in self.names}
        self.q_grasp = {name: choice[name][1] for name in self.names}
        self.grasp_in_pot = {name: choice[name][3] for name in self.names}
        self.place_turn_deg = math.degrees(math.atan2(self.placed[1, 0], self.placed[0, 0]) - rest_yaw)
        self.place_shift = (self.placed[:2, 3] - cooktop[:2, 3]).round(3).tolist()

    def choose_place(self, pot, cooktop, place_z, rest_yaw, choice):
        """Upright at the rest yaw plus a turn, over the cooktop plus a shift: the most reachable."""
        candidates = []
        for yaw in PLACE_YAWS:
            for dx, dy in PLACE_SHIFTS:
                placed = np.eye(4)
                placed[:3, :3] = yaw_rotation(rest_yaw + yaw)
                placed[:3, 3] = [cooktop[0, 3] + dx, cooktop[1, 3] + dy, place_z]
                over = placed.copy()
                over[2, 3] = self.lifted(pot)[2, 3]
                worst = 0.0
                for name in self.names:
                    q, in_pot = choice[name][2], choice[name][3]
                    for s in (0.25, 0.5, 0.75, 1.0):
                        q, p, r = self.ik[name].track(interpolate_pose(self.lifted(pot), over, s) @ in_pot, q, iterations=30)
                        worst = max(worst, p + 0.1 * r)
                    q, p, r = self.ik[name].track(placed @ in_pot, q, iterations=30)
                    worst = max(worst, p + 0.1 * r)
                candidates.append((round(worst, 3), abs(yaw), math.hypot(dx, dy), placed))
        worst, *_, placed = min(candidates, key=lambda c: c[:3])
        return worst, placed

    @staticmethod
    def lifted(pot):
        out = pot.copy()
        out[2, 3] += LIFT
        return out

    def begin_carry(self, pot, tcps):
        """Re-express the grasps from the measured pot and TCP poses; the carry starts from ``pot``."""
        self.rest = pot
        self.grasp_in_pot = {name: np.linalg.inv(pot) @ tcps[name] for name in self.names}

    def steps(self, seconds):
        return max(1, round(seconds / self.dt))

    def commands(self):
        """Yield ``(phase, {arm: Command})`` per control step; ``("begin_carry", None)`` marks the lift."""
        left, right = self.names
        holding = {name: Command(0.0, joints=self.homes[name]) for name in self.names}

        def segment(phase, seconds, make):
            n = self.steps(seconds)
            for k in range(n):
                step = dict(holding)
                step.update(make((k + 1) / n))
                yield phase, step
            holding.update(step)

        yield from segment("settle", 0.25, lambda s: {})
        for name in (left, right):
            grasp, home = self.grasp[name], self.homes[name]
            pre = back_along_approach(grasp, PREGRASP_BACK)
            above = back_along_approach(pre, 0.0, ABOVE_PREGRASP)
            q_above, *_ = self.ik[name].solve(above, [self.q_grasp[name]])
            yield from segment(f"{name}_reach", 2.0, lambda s: {name: Command(APPROACH_CLOSURE, joints=home + (q_above - home) * smooth(s))})
            yield from segment(f"{name}_descend", 1.5, lambda s: {
                name: Command(APPROACH_CLOSURE, pose=back_along_approach(pre, 0.0, ABOVE_PREGRASP * (1 - smooth(s))))})
            yield from segment(f"{name}_settle", 0.5, lambda s: {name: Command(APPROACH_CLOSURE, pose=pre)})
            yield from segment(f"{name}_approach", 2.0, lambda s: {
                name: Command(APPROACH_CLOSURE, pose=back_along_approach(grasp, PREGRASP_BACK * (1 - smooth(s))))})
            yield from segment(f"{name}_align", 0.75, lambda s: {name: Command(APPROACH_CLOSURE, pose=grasp)})
            yield from segment(f"{name}_close", 1.0, lambda s: {name: Command(
                min(1.0, APPROACH_CLOSURE + 2.0 * s * (1 - APPROACH_CLOSURE)), pose=grasp, servo=False)})
        yield "begin_carry", None

        def carry(a, b):
            return lambda s: {name: Command(1.0, pose=interpolate_pose(a(), b(), smooth(s)) @ self.grasp_in_pot[name])
                              for name in self.names}

        lifted = lambda: self.lifted(self.rest)  # noqa: E731
        over = lambda: np.r_[np.c_[self.placed[:3, :3], [*self.placed[:2, 3], lifted()[2, 3]]], [[0, 0, 0, 1]]]  # noqa: E731
        yield from segment("lift", 3.0, carry(lambda: self.rest, lifted))
        yield from segment("carry", 3.5, carry(lifted, over))
        yield from segment("lower", 2.0, carry(over, lambda: self.placed))
        placed = {name: self.placed @ self.grasp_in_pot[name] for name in self.names}
        yield from segment("release", 0.75, lambda s: {
            name: Command(1.0 - min(1.0, 2.0 * s), pose=placed[name], servo=False) for name in self.names})
        yield from segment("retreat", 1.5, lambda s: {name: Command(0.0, pose=back_along_approach(
            placed[name], RETREAT_BACK * smooth(s), RETREAT_UP * smooth(s))) for name in self.names})
        yield from segment("hold", 1.5, lambda s: {})


def arm_target(plan, name, command, servo, q_prev):
    """One arm's joint target for one step: ``(q, ik_err, commanded TCP pose or None)``.

    A joint command passes through; a pose command is servo-corrected and tracked by IK from
    ``q_prev``, the previous step's target.
    """
    if command.joints is not None:
        servo.history.clear()
        return command.joints, 0.0, None
    commanded = servo.command(command.pose)
    q, ik_err, _ = plan.ik[name].track(commanded, q_prev)
    return q, ik_err, commanded


def run_episode(env, wrapper, plan, record):
    """Drive one episode through the recorder wrapper. Returns the per-step trace."""
    import torch

    from probe_scene import ENV, contact_report, pot_pose
    from pot_grasps import pose_matrix

    spec, layout = env.robot.spec, env.robot.layout
    q_prev = {name: env.robot.arm(name).arm_joint_pos()[0].cpu().numpy().astype(float) for name in plan.names}
    servos = {name: Servo() for name in plan.names}
    commanded = {}

    def tcp(name):
        pose = env.robot.arm(name).eef_pose_w()[0].cpu().numpy()
        return pose_matrix(pose[:3], pose[3:7])

    trace = {"phase": [], "pot_pos": [], "pot_tilt": [], "stage1": [], "stage2": [], "contacts": [],
             **{f"{n}_{k}": [] for n in plan.names for k in ("grasping", "slip", "tcp_err", "ik_err")}}
    closed = {name: False for name in plan.names}  # gripper has closed on the pot at least once
    if record:
        wrapper.start_recording()
    for phase, step in plan.commands():
        if phase == "begin_carry":
            measured = {name: tcp(name) for name in plan.names}
            plan.begin_carry(pot_pose(env), measured)
            for name in plan.names:
                servos[name].rebase(measured[name], commanded[name])
            continue
        action = torch.zeros((1, layout.dim))
        for name, command in step.items():
            closed[name] |= command.closure > APPROACH_CLOSURE  # this arm's close phase has begun
            q, ik_err, pose = arm_target(plan, name, command, servos[name], q_prev[name])
            if pose is not None:
                commanded[name] = pose
            q_prev[name] = q
            action[0, layout.arm_slice(name)] = torch.as_tensor(q, dtype=torch.float32)
            action[0, layout.gripper_index(name)] = spec.manipulator(name).gripper.position(command.closure)
            trace[f"{name}_ik_err"].append(float(ik_err))
        _, _, terminated, truncated, info = wrapper.step(action)
        P = pot_pose(env)
        trace["phase"].append(phase)
        trace["pot_pos"].append(P[:3, 3].tolist())
        trace["pot_tilt"].append(float(math.acos(min(1.0, P[2, 2]))))
        trace["stage1"].append(bool(info["stage1_success"][0]))
        trace["stage2"].append(bool(info["stage2_success"][0]))
        # Unplanned robot contacts: any body with the workstation or cooktop, and any
        # non-finger body (or a finger before its gripper closes) with the pot.
        for pair, value in contact_report(f"{ENV}/Robot").items():
            robot_path, other_path = pair.split(" | ")
            robot_body = robot_path.split("/Robot/")[1].split("/")[0]
            other = other_path.replace(f"{ENV}/", "")
            arm = next((n for n in plan.names if f"_{n.split('_')[0]}_" in f"_{robot_body}"), None)
            planned = "finger" in robot_body and other.startswith("pot/") and closed.get(arm, False)
            if not planned:
                trace["contacts"].append([len(trace["phase"]) - 1, phase, robot_body, other, value["impulse_Ns"]])
        for name in plan.names:
            trace[f"{name}_grasping"].append(bool(env.robot.arm(name).is_grasping("pot")[0]))
            # Handle slip in the jaw: the TCP's drift in the pot frame since the carry began.
            trace[f"{name}_slip"].append(float(np.linalg.norm(
                (np.linalg.inv(P) @ tcp(name))[:3, 3] - plan.grasp_in_pot[name][:3, 3]))
                if phase in ("lift", "carry", "lower") else None)
            if step[name].joints is None:
                trace[f"{name}_tcp_err"].append(servos[name].update(tcp(name), step[name].servo))
            else:
                trace[f"{name}_tcp_err"].append(None)
        if bool(terminated.any() or truncated.any()):
            trace["terminated_at"] = len(trace["phase"]) - 1
            break
    return trace


def outcome(env, plan, trace):
    """Success, stage flags and the first failure cause, from the trace."""
    phases = trace["phase"]
    z = np.array([p[2] for p in trace["pot_pos"]])
    rest_z = plan.rest[2, 3]

    def frac(name, phase):
        values = [g for g, p in zip(trace[f"{name}_grasping"], phases) if p == phase]
        return float(np.mean(values)) if values else None

    result = {
        "demo": plan.demo, "plan_reach_error": plan.reach_error,
        "place_turn_deg": round(plan.place_turn_deg, 1), "place_shift_m": plan.place_shift,
        "pot_initial_xy_yaw": [*plan.initial[:2, 3].round(4).tolist(),
                               round(math.degrees(math.atan2(plan.initial[1, 0], plan.initial[0, 0])), 2)],
        "steps": len(phases), "seconds": len(phases) * env.step_dt,
        "success": bool(env.get_task_success()[0]),
        "stage1_pick": any(trace["stage1"]), "stage2_place": any(trace["stage2"]),
        "max_rise_m": float(z.max() - rest_z),
        "max_tilt_rad_while_carried": float(max([t for t, p in zip(trace["pot_tilt"], phases)
                                                 if p in ("lift", "carry", "lower")], default=0.0)),
        "terminated_at": trace.get("terminated_at"),
    }
    contacts = {}
    for _, phase, body, other, impulse in trace["contacts"]:
        key = f"{phase}: {body} | {other}"
        contacts[key] = [contacts.get(key, [0, 0.0])[0] + 1, max(contacts.get(key, [0, 0.0])[1], impulse)]
    result["unplanned_contacts"] = {k: {"steps": v[0], "max_impulse_Ns": v[1]} for k, v in contacts.items()}
    pot_xy = np.array([p[:2] for p in trace["pot_pos"]])
    first_lift = phases.index("lift") if "lift" in phases else len(phases)
    result["pot_pushed_before_lift_m"] = float(np.linalg.norm(pot_xy[:first_lift] - pot_xy[0], axis=1).max())
    result["phase_end"] = {}
    for phase in dict.fromkeys(phases):
        last = len(phases) - 1 - phases[::-1].index(phase)
        result["phase_end"][phase] = {
            "pot_rise_m": round(float(z[last] - rest_z), 4), "tilt_rad": round(trace["pot_tilt"][last], 3),
            **{f"{n}_grasp": trace[f"{n}_grasping"][last] for n in plan.names},
            **{f"{n}_tcp_err": trace[f"{n}_tcp_err"][last] and round(trace[f"{n}_tcp_err"][last], 4) for n in plan.names}}
    for name in plan.names:
        result[f"{name}_grasp_frac"] = {p: frac(name, p) for p in ("lift", "carry", "lower", "retreat")}
        errs = [e for e, p in zip(trace[f"{name}_tcp_err"], phases) if e is not None and p in ("lift", "carry", "lower")]
        result[f"{name}_max_tcp_err_carry_m"] = float(max(errs)) if errs else None
        result[f"{name}_max_ik_err_m"] = float(max(trace[f"{name}_ik_err"]))
        slips = [s for s in trace[f"{name}_slip"] if s is not None]
        result[f"{name}_max_slip_m"] = float(max(slips)) if slips else None
    if result["success"]:
        cause = None
    elif result["terminated_at"] is not None:
        cause = f"terminated at step {result['terminated_at']} ({phases[-1]})"
    elif not result["stage1_pick"]:
        lost = [n for n in plan.names if (result[f"{n}_grasp_frac"]["lift"] or 0) < 0.5]
        cause = f"no pick: rise {result['max_rise_m']:.3f} m, weak grasp {lost}"
    else:
        cause = "picked but not placed"
    if cause is not None:
        notes = [f"max IK error {max(result[f'{n}_max_ik_err_m'] for n in plan.names):.3f} m (plan {plan.reach_error:.3f} m)"]
        if result["unplanned_contacts"]:
            notes.append(f"unplanned contacts {sorted(result['unplanned_contacts'])}")
        notes.append(f"pot pushed {result['pot_pushed_before_lift_m']:.3f} m before lift")
        cause = f"{cause}; " + "; ".join(notes)
    result["failure"] = cause
    return result



class SlotEpisode:
    """One env slot's run of a :class:`Plan`, advanced one control step per call.

    The order per step is ``run_episode``'s: update each servo from the TCP the last
    command reached, take the plan's next command (re-expressing the grasps at
    ``begin_carry``), then solve the arms' targets. After the plan ends the last action holds.
    """

    def __init__(self, env, plan, slot):
        self.env, self.plan, self.slot = env, plan, slot
        self.commands = plan.commands()
        self.servos = {name: Servo() for name in plan.names}
        self.q_prev = {name: env.robot.arm(name).arm_joint_pos()[slot].cpu().numpy().astype(float)
                       for name in plan.names}
        self.commanded, self.step, self.action = {}, None, None

    def tcp(self, name):
        from pot_grasps import pose_matrix

        pose = self.env.robot.arm(name).eef_pose_w()[self.slot].cpu().numpy()
        return pose_matrix(pose[:3], pose[3:7])

    def next_action(self, action):
        """Fill ``action`` (the layout's 1-D row) with this step's targets, or hold the last one."""
        import torch

        from probe_scene import pot_pose

        if self.step is not None:
            for name, command in self.step.items():
                if command.joints is None:
                    self.servos[name].update(self.tcp(name), command.servo)
        phase, self.step = next(self.commands, (None, None))
        if phase == "begin_carry":
            measured = {name: self.tcp(name) for name in self.plan.names}
            self.plan.begin_carry(pot_pose(self.env, self.slot), measured)
            for name in self.plan.names:
                self.servos[name].rebase(measured[name], self.commanded[name])
            phase, self.step = next(self.commands, (None, None))
        if self.step is None:
            action[:] = self.action
            return
        layout, spec = self.env.robot.layout, self.env.robot.spec
        for name, command in self.step.items():
            q, _, pose = arm_target(self.plan, name, command, self.servos[name], self.q_prev[name])
            if pose is not None:
                self.commanded[name] = pose
            self.q_prev[name] = q
            action[layout.arm_slice(name)] = torch.as_tensor(q, dtype=action.dtype)
            action[layout.gripper_index(name)] = spec.manipulator(name).gripper.position(command.closure)
        self.action = action.clone()


class PotProgram:
    """The Phase 5 scripted episode as an evaluation model: a fresh :class:`Plan` per slot and reset.

    Like the YAM programs it reads the simulator's pot, cooktop and TCP poses to plan.
    """

    def __init__(self, env, demos):
        from usd_fk import UsdChain

        self.env = env
        self.chain = UsdChain(env.scene["robot"].cfg.spawn.usd_path)
        self.demos = demos
        self.episodes = [None] * env.num_envs

    def predict(self, inputs):
        import torch

        if inputs.slots != tuple(range(self.env.num_envs)):
            raise ValueError("The pot program requires every environment slot each step")
        actions = inputs.state.to(dtype=torch.float32).clone()
        for slot, action in enumerate(actions):
            if self.episodes[slot] is None:
                self.episodes[slot] = SlotEpisode(self.env, Plan(self.env, self.chain, self.demos, slot), slot)
            self.episodes[slot].next_action(action)
        return actions.unsqueeze(1)

    def on_episode_end(self, slot):
        self.episodes[slot] = None


def create_policy(*, env, assets, config):
    """Evaluation factory: ``evaluate.py --robot openarm --policy scripts.openarm.scripted_pot_episode:create_policy``.

    ``config["demos"]`` is the glob of YAM pot demos for the handle grasps (default: the
    evaluated pot pair's, e.g. ``pot_000000.npz``).
    """
    global Rotation, Slerp
    from scipy.spatial.transform import Rotation, Slerp

    from pot_grasps import demo_grasps

    from simscale.evaluation.yam_policy_wrapper import YamActionChunkPolicy

    if env.robot.spec.name != "openarm":
        raise ValueError(f"The scripted pot episode drives the OpenArm, not {env.robot.spec.name!r}")
    if int(config.get("n_action_steps", 1)) != 1 or int(config.get("warmup_steps", 0)) != 0:
        raise ValueError("The scripted pot program needs one action per step and no warmup")
    pair = Path(assets["pot"]).name.rsplit("_", 1)[-1]
    demos = demo_grasps(config.get("demos", f"pot_{pair}.npz"))
    if not demos:
        raise ValueError(f"No YAM pot demos match {config.get('demos', f'pot_{pair}.npz')!r}")
    return YamActionChunkPolicy(PotProgram(env, demos), layout=env.robot.layout,
                                num_envs=env.num_envs, device=env.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pair", default="000000", help="pot/cooktop asset index")
    parser.add_argument("--demos", default="pot_000000.npz", help="glob of YAM pot demos for the handle grasps")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--output_name", default="openarm_scripted_pot")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--save", choices=("success", "all", "none"), default="success")
    add_simulation_args(parser)
    args = parser.parse_args()

    from simscale.configs import resolve_device

    overrides = {"robot": {"name": "openarm"}}
    args.device = resolve_device(TASK, "teleoperation", None, overrides)
    session = launch_app(args)

    # scipy must load after Kit (loading it first crashes Kit's startup).
    global Rotation, Slerp
    from scipy.spatial.transform import Rotation, Slerp
    import torch

    from pot_grasps import demo_grasps
    from usd_fk import UsdChain

    from simscale.teleoperation import TeleopManagerWrapper
    from simscale.utils.task_creation import create_task_environment

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    assets = {"pot": str(ASSETS / "Pot_eval" / f"cooking_pot_{args.pair}"),
              "cooktop": str(ASSETS / "Cooktop_eval" / f"induction_cooktop_{args.pair}")}
    env = create_task_environment(TASK, assets, mode="teleoperation", device=args.device, num_envs=1,
                                  config_overrides=overrides, enable_self_collisions=False,
                                  enable_gripper_grasp_clamp=False, enable_grasp_ray_viz=False, seed=args.seed)
    env.cfg.env_name = TASK
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wrapper = TeleopManagerWrapper(env, output_dir=str(args.output_dir), output_filename=args.output_name,
                                   demos_per_asset=args.episodes)
    wrapper.set_recording_assets(assets)
    chain = UsdChain(env.scene["robot"].cfg.spawn.usd_path)
    demos = demo_grasps(args.demos)

    results = []
    env.reset()
    for episode in range(args.episodes):
        plan = Plan(env, chain, demos)
        trace = run_episode(env, wrapper, plan, record=args.save != "none")
        result = outcome(env, plan, trace)
        result["episode"] = episode
        keep = args.save == "all" or (args.save == "success" and result["success"])
        result["saved"] = bool(keep and wrapper.save_trajectory()) if keep else False
        if not keep:
            wrapper.reset_task()
        results.append(dict(result, trace=trace))
        print("EPISODE", json.dumps(result), flush=True)
        args.report.write_text(json.dumps({"episodes": results}, default=float))

    summary = {
        "robot": env.robot.spec.name, "step_dt": env.step_dt, "physics_dt": env.physics_dt,
        "episodes": len(results), "successes": sum(r["success"] for r in results),
        "success_rate": sum(r["success"] for r in results) / len(results),
        "failures": [{"episode": r["episode"], "cause": r["failure"]} for r in results if not r["success"]],
        "hdf5": str(args.output_dir / f"{args.output_name}.hdf5"),
        "saved": sum(r["saved"] for r in results),
    }
    print("SUMMARY", json.dumps(summary), flush=True)
    args.report.write_text(json.dumps({"summary": summary, "episodes": results}, default=float))
    wrapper.close()
    env.close()
    session.close()


if __name__ == "__main__":
    main()
