"""Offline IK for the OpenArm TCP and the YAM PutPotOnCooktop handle grasps mapped onto it (pxr + scipy).

FK comes from the USD joint frames (``usd_fk.UsdChain``, verified against PhysX to 1e-6 m in
Phase 1). IK is bounded least squares inside the USD joint limits, as in the design's reach
scripts (design section 5.4).

A YAM grasp becomes an OpenArm TCP target as in section 5.4: the YAM pad centroid sits
0.096 m along ``link_6`` +Z; the OpenArm TCP puts its own pad centroid (0.0388 m behind the
fingertip plane along the approach) on that point, with the same approach (+Z) and closing
axis (YAM +X, OpenArm +Y). Both rolls about the approach are returned (symmetric jaws).
"""

import glob
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from usd_fk import AXIS

YAM_PAD = 0.096          # YAM link_6 origin to pad centroid along +Z (design section 5.4)
OPENARM_PAD = 0.0388     # OpenArm TCP (fingertip plane) to pad centroid, against the approach
# OpenArm TCP axes in the YAM link_6 frame: x = -y_yam, y = x_yam (closing), z = z_yam (approach).
ROLLS = (np.column_stack([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.column_stack([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]))
DEMOS = Path(__file__).resolve().parents[2] / "simscale" / "evaluation" / "programs" / "data"
# Plans keep clear of postures the calibrated arm cannot hold. With joints 1 and 3 coaxial
# (joint 2 near -pi/2 on the left) the TCP sees only q1 + q3; in Phase 5 the two drives
# then fought across joint 3's stop (+46 Nm against -28 Nm) and the TCP stayed 14 cm off.
LIMIT_MARGIN = 0.1                        # rad kept inside each USD joint limit
COAXIAL_COS = math.cos(math.radians(25))  # |cos| between the joint 1 and joint 3 axes allowed


class ArmIK:
    """FK and IK of one OpenArm side's TCP in the world, for a robot root pose ``root`` (4x4)."""

    def __init__(self, chain, side, root):
        self.side = side
        self.joints = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
        records = {j["name"]: j for j in chain.authored}
        self.limits = np.array([records[j]["limits"] for j in self.joints])
        self.bounds = self.limits + [LIMIT_MARGIN, -LIMIT_MARGIN]
        body, path = f"openarm_{side}_ee_tcp", []
        while body != chain.root:
            path.append(chain.joints[body])
            body = path[-1]["parent"]
        # Each joint: T = frame0 @ motion(q) @ inv(frame1); fixed joints have no motion.
        self.path = [(j["frame0"], np.linalg.inv(j["frame1"]), AXIS[j["axis"]] if j["type"] == "PhysicsRevoluteJoint" else None)
                     for j in reversed(path)]
        self.root = np.asarray(root, float)

    def fk(self, q):
        T, k = self.root.copy(), 0
        for frame0, inv1, axis in self.path:
            if axis is None:
                T = T @ frame0 @ inv1
            else:
                rotvec = np.zeros(3)
                rotvec[axis] = q[k]
                k += 1
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
                T = T @ frame0 @ motion @ inv1
        return T

    def coaxial(self, q):
        """How far the joint 1 and joint 3 axes are past ``COAXIAL_COS`` (0 when clear)."""
        T, k, axes = self.root.copy(), 0, []
        for frame0, inv1, axis in self.path:
            if axis is None:
                T = T @ frame0 @ inv1
                continue
            A = T @ frame0
            axes.append(A[:3, axis])
            if len(axes) == 3:
                break
            rotvec = np.zeros(3)
            rotvec[axis] = q[k]
            k += 1
            motion = np.eye(4)
            motion[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
            T = A @ motion @ inv1
        return max(0.0, abs(float(axes[0] @ axes[2])) - COAXIAL_COS)

    def solve(self, target, seeds):
        """Best of the seeds inside ``bounds`` and clear of coaxial joints 1 and 3:
        ``(q, position error m, rotation error rad)``."""
        def residual(q):
            T = self.fk(q)
            return np.r_[T[:3, 3] - target[:3, 3], 0.1 * Rotation.from_matrix(target[:3, :3].T @ T[:3, :3]).as_rotvec(),
                         self.coaxial(q)]

        best = None
        for seed in seeds:
            seed = np.clip(seed, self.bounds[:, 0] + 1e-6, self.bounds[:, 1] - 1e-6)
            result = least_squares(residual, seed, bounds=(self.bounds[:, 0], self.bounds[:, 1]),
                                   xtol=1e-8, ftol=1e-10, max_nfev=400)
            errors = pose_error(self.fk(result.x), target)
            if best is None or errors[0] + 0.1 * errors[1] < best[1] + 0.1 * best[2]:
                best = (result.x, *errors)
            if errors[0] < 0.005 and errors[1] < 0.05:
                break
        return best

    def track(self, target, q, iterations=8, damping=1e-3):
        """Damped least-squares IK from ``q`` (the previous solution): ``(q, pos err m, rot err rad)``.

        For targets that move a little per control step; ``solve`` is the global search. Stays
        inside ``bounds``; the null space of the TCP task turns joints 1 and 3 apart.
        """
        q = np.clip(np.asarray(q, float), self.bounds[:, 0], self.bounds[:, 1])

        def error(T):
            return np.r_[target[:3, 3] - T[:3, 3], Rotation.from_matrix(target[:3, :3] @ T[:3, :3].T).as_rotvec()]

        T = self.fk(q)
        e = error(T)
        for _ in range(iterations):
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                break
            J = np.empty((6, 7))
            for k in range(7):
                dq = q.copy()
                dq[k] += 1e-6
                J[:, k] = (e - error(self.fk(dq))) / 1e-6
            J_pinv = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(6))
            step = J_pinv @ e
            if (c := self.coaxial(q)) > 0:
                gradient = np.array([(self.coaxial(q + 1e-4 * np.eye(7)[k]) - c) / 1e-4 for k in range(7)])
                step -= (np.eye(7) - J_pinv @ J) @ gradient * (c / max(gradient @ gradient, 1e-9))
            q = np.clip(q + step, self.bounds[:, 0], self.bounds[:, 1])
            T = self.fk(q)
            e = error(T)
        return (q, *pose_error(T, target))

    def seeds(self, *extra):
        sign = 1.0 if self.side == "left" else -1.0
        return [*extra, np.array([0, 0, 0, np.pi / 2, 0, 0, 0]),
                np.array([-0.5 * sign, -0.3 * sign, 0, 1.6, 0, 0, 0]),
                np.array([-0.9 * sign, 0, 0, 1.2, 0, 0.3, 0.4 * sign])]


def pose_error(T, target):
    """Position error (m) and rotation angle error (rad)."""
    return (float(np.linalg.norm(T[:3, 3] - target[:3, 3])),
            float(np.linalg.norm(Rotation.from_matrix(target[:3, :3].T @ T[:3, :3]).as_rotvec())))


def yam_to_tcp(link6):
    """YAM link_6 world pose -> the two OpenArm TCP world poses with the same pad centroid and axes."""
    pad = link6[:3, :3] @ np.array([0, 0, YAM_PAD]) + link6[:3, 3]
    targets = []
    for roll in ROLLS:
        T = np.eye(4)
        T[:3, :3] = link6[:3, :3] @ roll
        T[:3, 3] = pad + T[:3, 2] * OPENARM_PAD
        targets.append(T)
    return targets


def demo_grasps(pattern="pot_000000.npz"):
    """Each YAM demo's handle grasp per arm, relative to the pot's initial pose.

    The grasp step is the first step whose gripper command closes past -0.02 m
    (YAM is open at -0.0475, closed at 0). Returns ``[{"file", "episode", "left", "right"}]``
    with 4x4 ``inv(pot) @ link_6`` per side.
    """
    out = []
    for path in sorted(glob.glob(str(DEMOS / pattern))):
        data = np.load(path)
        for e in range(data["actions"].shape[0]):
            length = int(data["lengths"][e])
            actions, pot = data["actions"][e, :length], data["pot_pose"][e].astype(float)
            record = {"file": Path(path).name, "episode": e}
            for side, column in (("left", 6), ("right", 13)):
                step = int(np.argmax(actions[:, column] > -0.02))
                record[side] = np.linalg.inv(pot) @ data[f"{side}_pose"][e, step].astype(float)
                record[f"{side}_step"] = step
            out.append(record)
    return out


def pose_matrix(position, quat_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = position
    return T


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])
