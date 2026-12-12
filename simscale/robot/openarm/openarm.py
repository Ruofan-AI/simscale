"""Calibrated OpenArm articulation: one bimanual articulation from the released USD.

The robot USD (variant ``umi_grippers_v3``) is ~90 MB and is not vendored. Callers
pass its path; the builder verifies it against ``USD_SHA256`` before use.
"""

import functools
import hashlib
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

USD_SHA256 = "2470d34e6cb5f7f620e448f571294154721c1c2198971f3731fa0d00debb0aaa"
HOME = (0.0, 0.0, 0.0, 1.5707963267948966, 0.0, 0.0, 0.0)
FINGER_OPEN = 0.0472


def verify_usd(usd_path) -> Path:
    path = Path(usd_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != USD_SHA256:
        raise ValueError(f"OpenArm USD {path} has sha256 {digest}, expected {USD_SHA256}")
    return path


def calibrated_actuators(physics_dt=0.001, control_dt=0.025, drive_profile="vr-shoulder-kd30", home=HOME,
                         armature=None):
    """Explicit calibrated arms and implicit grippers, as in arena's calibrated robot.

    ``armature`` lists joint 1..7's armature (kg m^2) for both arms; None keeps the USD's (none).
    """
    from .actuator import CalibratedActuatorCfg

    homes = home if isinstance(home, dict) else {"left": home, "right": home}
    actuators = {
        f"{side}_arm": CalibratedActuatorCfg(
            side=side,
            physics_dt=physics_dt,
            control_dt=control_dt,
            drive_profile=drive_profile,
            home=tuple(homes[side]),
            joint_names_expr=[f"openarm_{side}_joint{index}" for index in range(1, 8)],
            armature=None if armature is None else {
                f"openarm_{side}_joint{index}": float(value) for index, value in enumerate(armature, 1)
            },
            actuator_effort_limit={
                f"openarm_{side}_joint[1-2]": 54.0,
                f"openarm_{side}_joint[3-4]": 28.0,
                f"openarm_{side}_joint[5-7]": 10.0,
            },
            # Leave room for the bounded external plant residual after motor clipping.
            joint_effort_limit={
                f"openarm_{side}_joint[1-2]": 57.0,
                f"openarm_{side}_joint[3-4]": 31.0,
                f"openarm_{side}_joint[5-7]": 11.0,
            },
        )
        for side in ("left", "right")
    }
    actuators["grippers"] = ImplicitActuatorCfg(
        joint_names_expr=["openarm_(left|right)_finger_joint.*"],
        stiffness=1500.0,
        damping=40.0,
        joint_effort_limit=30.0,
    )
    return actuators


@functools.cache
def replayed_articulation_class():
    """The PhysX articulation, with its per-physics-step Warp launches replayed on the CPU.

    The calibrated law needs 1 kHz CPU physics: 25 physics steps per 40 Hz command, each
    writing actuator commands and refreshing joint state through Isaac Lab, which launches
    Warp kernels (implicit gripper drive, the explicit arms' output scatter, joint
    acceleration). On the CPU each launch packs its arguments in Python for longer than the
    kernel runs. The launches repeat on the same buffers every step, so they replay from
    recorded launches (:mod:`simscale.utils.warp_replay`): same kernels, same buffers.
    """
    import isaaclab.actuators.actuator_collection as actuator_collection
    import isaaclab.assets.articulation.ordering_kernels as ordering_kernels
    import isaaclab.utils.warp.launch_cache as launch_cache
    import isaaclab_physx.assets.articulation.articulation_data as articulation_data
    from isaaclab_physx.assets.articulation import Articulation

    from simscale.utils.warp_replay import replayed_launches

    class ReplayedArticulation(Articulation):
        def __init__(self, cfg):
            super().__init__(cfg)
            self._launches = {}

        def write_data_to_sim(self):
            if str(self.device).startswith("cuda"):
                return super().write_data_to_sim()
            with replayed_launches(self._launches, actuator_collection, launch_cache, ordering_kernels):
                super().write_data_to_sim()

        def update(self, dt):
            if str(self.device).startswith("cuda"):
                return super().update(dt)
            with replayed_launches(self._launches, articulation_data):
                super().update(dt)

    return ReplayedArticulation


def openarm_articulation(usd_path, actuators, *, prim_path="{ENV_REGEX_NS}/Robot", pos=(0.0, 0.0, 0.0),
                         rot=(0.0, 0.0, 0.0, 1.0), joint_pos=None):
    """Spawn the USD unchanged: its masses and solver settings are part of the calibration.

    ``rot`` is xyzw. ``joint_pos`` defaults to the home pose with open fingers.
    """
    if joint_pos is None:
        joint_pos = {f"openarm_{side}_joint{i}": value for side in ("left", "right") for i, value in enumerate(HOME, 1)}
        joint_pos["openarm_(left|right)_finger_joint.*"] = FINGER_OPEN
    return ArticulationCfg(
        class_type=replayed_articulation_class(),
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(usd_path=str(verify_usd(usd_path)), activate_contact_sensors=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=pos, rot=rot, joint_pos=joint_pos),
        actuators=actuators,
        soft_joint_pos_limit_factor=1.0,
    )


def build_articulations(spec) -> dict:
    """``{"robot": ArticulationCfg}``: both arms in the one articulation, from the spec.

    The arm law runs at the robot's own physics and control rates, starting from each
    manipulator's home pose, on joints with the robot's ``arm_armature``.
    """
    (name,) = spec.articulations
    raw = spec.raw["articulations"][name]
    pose = spec.articulations[name]
    sim = spec.simulation
    joint_pos = {}
    for manipulator in spec.manipulators:
        joint_pos.update(zip(manipulator.arm_joints, manipulator.home))
        joint_pos.update({joint: manipulator.gripper.open for joint in manipulator.gripper.joints})
    actuators = calibrated_actuators(
        sim.physics_dt, sim.control_dt, drive_profile=raw["drive_profile"],
        home={m.side: m.home for m in spec.manipulators}, armature=raw["arm_armature"],
    )
    w, x, y, z = pose.quaternion
    return {name: openarm_articulation(
        os.path.expandvars(os.path.expanduser(raw["usd"])), actuators,
        prim_path=f"{{ENV_REGEX_NS}}/{pose.prim_root}", pos=pose.position, rot=(x, y, z, w), joint_pos=joint_pos,
    )}
