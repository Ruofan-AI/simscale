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

The episode runner and the evaluation program that drive a :class:`Plan` follow.
"""

import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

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

