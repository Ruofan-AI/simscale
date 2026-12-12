"""Reference FK built from the USD joint frames (pxr only, no PhysX).

Same method as the design doc's ``kin.py``: each joint contributes
``T(localPos0, localRot0) @ motion(q) @ inv(T(localPos1, localRot1))``.
"""

import numpy as np
from scipy.spatial.transform import Rotation

AXIS = {"X": 0, "Y": 1, "Z": 2}


def _transform(pos, quat):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    T[:3, 3] = list(pos)
    return T


class UsdChain:
    def __init__(self, usd_path, root_body="openarm_body_link"):
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.Open(str(usd_path))
        self.root = root_body
        self.joints = {}  # child body -> joint record
        self.authored = []  # joint prims in stage traversal order
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            kind = prim.GetTypeName()
            record = dict(
                name=prim.GetName(), type=kind,
                parent=body0[0].name if body0 else None,
                frame0=_transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                frame1=_transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()),
            )
            if kind in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
                typed = (UsdPhysics.RevoluteJoint if kind == "PhysicsRevoluteJoint" else UsdPhysics.PrismaticJoint)(prim)
                scale = np.pi / 180 if kind == "PhysicsRevoluteJoint" else 1.0
                record.update(axis=typed.GetAxisAttr().Get(),
                              limits=(typed.GetLowerLimitAttr().Get() * scale, typed.GetUpperLimitAttr().Get() * scale))
                self.authored.append(record)
            if body0:
                self.joints[body1[0].name] = record

    def fk(self, body, q):
        """Pose of ``body`` in the robot root frame. ``q`` maps joint name to rad or m."""
        chain = []
        while body != self.root:
            chain.append(self.joints[body])
            body = chain[-1]["parent"]
        T = np.eye(4)
        for j in reversed(chain):
            motion = np.eye(4)
            if j["type"] == "PhysicsRevoluteJoint":
                rotvec = np.zeros(3)
                rotvec[AXIS[j["axis"]]] = q.get(j["name"], 0.0)
                motion[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
            elif j["type"] == "PhysicsPrismaticJoint":
                motion[AXIS[j["axis"]], 3] = q.get(j["name"], 0.0)
            T = T @ j["frame0"] @ motion @ np.linalg.inv(j["frame1"])
        return T
