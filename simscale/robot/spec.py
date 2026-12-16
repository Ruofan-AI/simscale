"""Typed robot specification loaded from ``configs/robot/<name>.yaml``.

A :class:`RobotSpec` is the single structured source of a robot's hardware facts —
gripper limits, arm base poses, camera calibration, table geometry, finger topology,
controller gains, and physics (gravity). It is intentionally **IsaacLab-free** so it can
be imported anywhere (including before the simulator launches); the IsaacLab
``ArticulationCfg`` is built from it in :mod:`simscale.robot.yam`.

Use :func:`get_robot` to obtain the spec for a named robot, e.g. ``get_robot("yam")``. Pass
``overrides=`` to deep-merge a task's ``robot:`` block over the YAML for a per-task spec.
"""

import os
import math
from pathlib import Path

import yaml

from simscale.configs.loader import deep_merge

from .manipulator import (
    ActionLayout,
    ArticulationSpec,
    FingerSpec,
    GripperSpec,
    Manipulator,
    SimulationSpec,
)

_ROBOT_CFG_DIR = os.path.join(Path(__file__).resolve().parent.parent, "configs", "robot")

# A finger contact sensor's scene attribute is "<manipulator>_<finger_key>" + this suffix
# (e.g. "left_arm_lf_contact"). The grasp detector keys off the same convention.
_CONTACT_SENSOR_SUFFIX = "_contact"


def _parse_manipulator(name: str, data: dict, articulations: dict) -> Manipulator:
    if data["articulation"] not in articulations:
        raise ValueError(f"Manipulator {name} uses unknown articulation {data['articulation']!r}")
    gripper = data["gripper"]
    return Manipulator(
        name=name,
        side=data["side"],
        articulation=data["articulation"],
        arm_joints=tuple(data["arm_joints"]),
        gripper=GripperSpec(
            command_joint=gripper["command_joint"],
            mirror_joints=tuple(gripper.get("mirror_joints") or ()),
            open=float(gripper["open"]),
            closed=float(gripper["closed"]),
        ),
        eef_body=data["eef_body"],
        attach_body=data["attach_body"],
        fingers=tuple(
            FingerSpec(
                key=key,
                path=finger["path"],
                keypoints=(tuple(tuple(float(v) for v in point) for point in finger["keypoints"])
                           if finger.get("keypoints") else None),
            )
            for key, finger in data["fingers"].items()
        ),
        home=tuple(float(v) for v in data["home"]),
    )


class RobotSpec:
    """Structured, read-only view over a robot's ``configs/robot/<name>.yaml``.

    Property accessors return the parsed sub-dicts as-is; the typed accessors below them
    return calibrated values in the shapes the rest of the codebase expects (tuples for
    poses, floats for joint positions). ``raw`` is the full parsed document — an escape
    hatch for fields that do not yet have a dedicated accessor.
    """

    def __init__(self, name: str, data: dict):
        """Wrap a parsed robot-calibration document.

        Args:
            name (str): Robot name (the YAML stem under ``configs/robot/``).
            data (dict): The parsed ``configs/robot/<name>.yaml`` document.
        """
        self.name = name
        self.raw = data
        self.articulations = {
            key: ArticulationSpec(
                name=key,
                prim_root=value["prim_root"],
                position=tuple(float(v) for v in value["position"]),
                quaternion=tuple(float(v) for v in value["quaternion"]),
            )
            for key, value in data["articulations"].items()
        }
        self.manipulators = tuple(
            _parse_manipulator(key, value, self.articulations)
            for key, value in data["manipulators"].items()
        )
        sides = [m.side for m in self.manipulators]
        if len(set(sides)) != len(sides):
            raise ValueError(f"{name} manipulators repeat a side: {sides}")
        sim = data["simulation"]
        self.simulation = SimulationSpec(
            physics_dt=float(sim["physics_dt"]),
            decimation=int(sim["decimation"]),
            use_newton_actuators=bool(sim.get("use_newton_actuators", False)),
            enhanced_determinism=bool(sim.get("enhanced_determinism", False)),
            device=sim.get("device"),
        )
        self.action_layout = ActionLayout(self.manipulators)

    # ---- manipulators --------------------------------------------------
    @property
    def arm_names(self) -> list:
        """Manipulator names in action order, e.g. ``["left_arm", "right_arm"]``."""
        return [m.name for m in self.manipulators]

    def manipulator(self, name: str) -> Manipulator:
        """The manipulator called ``name`` (a key of ``manipulators:``)."""
        for m in self.manipulators:
            if m.name == name:
                return m
        raise KeyError(f"{self.name} has no manipulator {name!r}; has {self.arm_names}")

    def manipulators_of(self, articulation: str) -> list:
        """Manipulators that live in one articulation, in action order."""
        return [m for m in self.manipulators if m.articulation == articulation]

    # ---- cameras -------------------------------------------------------
    @property
    def cameras(self) -> dict:
        """Raw cameras block.

        Returns:
            dict: Per-camera ``position`` / ``quaternion_opengl`` / ``intrinsics``,
                plus the shared ``intrinsic_resolution``.
        """
        return self.raw["cameras"]

    @property
    def camera_names(self) -> list:
        """Camera names, in declaration order.

        Returns:
            list[str]: The keys under ``cameras:`` excluding ``intrinsic_resolution``.
        """
        return [k for k in self.raw["cameras"] if k != "intrinsic_resolution"]

    def camera_prim_path(self, name: str) -> str:
        """Scene prim path (mount) of a camera.

        Args:
            name (str): A camera name from :attr:`camera_names`.

        Returns:
            str: Its prim path; the parent prim decides world-fixed vs arm-mounted.
        """
        return self.raw["cameras"][name]["prim_path"]

    def camera_lerobot_key(self, name: str) -> str:
        """LeRobot dataset RGB key for a camera (``observation.images.<key>``).

        Args:
            name (str): A camera name from :attr:`camera_names`.

        Returns:
            str: The recorded RGB key suffix (e.g. ``"top_rgb"``).
        """
        return self.raw["cameras"][name]["lerobot_key"]

    def camera_position(self, name: str) -> tuple:
        """Position of a camera.

        Args:
            name (str): ``"top"``, ``"left_wrist"``, or ``"right_wrist"``.

        Returns:
            tuple[float, float, float]: ``(x, y, z)`` in meters.
        """
        return tuple(self.raw["cameras"][name]["position"])

    def camera_quaternion_opengl(self, name: str) -> tuple:
        """Orientation of a camera in the OpenGL convention.

        Args:
            name (str): ``"top"``, ``"left_wrist"``, or ``"right_wrist"``.

        Returns:
            tuple[float, float, float, float]: Quaternion ``(x, y, z, w)``.
        """
        w, x, y, z = self.raw["cameras"][name]["quaternion_opengl"]
        return x, y, z, w

    def camera_intrinsics(self, name: str) -> dict:
        """Pinhole intrinsics of a camera.

        Args:
            name (str): ``"top"``, ``"left_wrist"``, or ``"right_wrist"``.

        Returns:
            dict: ``{"fx", "fy", "cx", "cy"}`` in pixels.
        """
        return dict(self.raw["cameras"][name]["intrinsics"])

    @property
    def intrinsic_resolution(self) -> tuple:
        """Resolution the camera intrinsics were calibrated at.

        Returns:
            tuple[int, int]: ``(width, height)`` in pixels. Decoupled from the render
                resolution so a render override preserves the field of view.
        """
        return tuple(self.raw["cameras"]["intrinsic_resolution"])

    # ---- fingers / grasp -----------------------------------------------
    @property
    def finger_friction(self) -> float | None:
        """Static and dynamic friction applied to every finger body, or None to keep the USD's."""
        value = self.raw.get("finger_friction")
        if value is None:
            return None
        value = float(value)
        if value < 0.0:
            raise ValueError(f"{self.name} finger_friction must be non-negative, got {value}")
        return value

    def contact_sensor_name(self, arm_name: str, finger_key: str) -> str:
        """Scene attribute of one finger's contact sensor, e.g. ``"left_arm_lf_contact"``."""
        return f"{arm_name}_{finger_key}{_CONTACT_SENSOR_SUFFIX}"

    def contact_sensor_topology(self) -> dict:
        """``{manipulator: [(sensor_name, "<prim_root>/<finger path>"), ...]}`` for every finger."""
        return {
            m.name: [
                (self.contact_sensor_name(m.name, finger.key),
                 f"{self.articulations[m.articulation].prim_root}/{finger.path}")
                for finger in m.fingers
            ]
            for m in self.manipulators
        }

    @property
    def grasp_detection(self) -> dict:
        """Grasp-detection thresholds; a missing key falls back to the detector default."""
        return self.raw.get("grasp", {})

    # ---- controller ----------------------------------------------------
    @property
    def controller_randomization(self) -> dict | None:
        """Validated reset-time arm gain scales, or None when disabled."""
        config = self.raw.get("controller_randomization", {})
        if not isinstance(config, dict):
            raise ValueError("robot.controller_randomization must be a mapping")
        if set(config) - {"enabled", "kp_scale", "kd_scale"}:
            raise ValueError("Unknown robot.controller_randomization field")
        if not isinstance(config.get("enabled", False), bool):
            raise ValueError("robot.controller_randomization.enabled must be a boolean")
        ranges = {}
        for key in ("kp_scale", "kd_scale"):
            value = config.get(key, [1.0, 1.0])
            if (not isinstance(value, (list, tuple)) or len(value) != 2
                    or any(isinstance(x, bool) or not isinstance(x, (int, float))
                           or not math.isfinite(x) or x <= 0 for x in value)
                    or value[0] > value[1]):
                raise ValueError(f"robot.controller_randomization.{key} must be two positive finite ordered scales")
            ranges[key] = tuple(float(x) for x in value)
        return ranges if config.get("enabled", False) else None

    # ---- physics -------------------------------------------------------
    @property
    def disable_gravity(self) -> bool:
        """Whether the arms spawn gravity-compensated (no gravity on the robot bodies).

        A robot property, read from the optional ``physics`` block in
        ``configs/robot/<name>.yaml``. Defaults to ``True`` (arms gravity-compensated in
        sim) when unset. The physics scene itself always keeps real gravity; this only
        toggles it on the robot's rigid bodies.

        Returns:
            bool: ``True`` to disable gravity on the arm bodies (the default).
        """
        return self.raw.get("physics", {}).get("disable_gravity", True)


def get_robot(name: str = "yam", overrides: dict | None = None) -> RobotSpec:
    """Load the :class:`RobotSpec` for a named robot from ``configs/robot/<name>.yaml``.

    ``overrides`` is an optional nested dict deep-merged over the parsed YAML before the
    spec is built — the generic channel through which a task can override *any* robot
    property (e.g. ``{"physics": {"disable_gravity": False}}`` or ``{"controller":
    {"joint1": {"stiffness": 60.0}}}``). Because every :class:`RobotSpec` accessor reads lazily from
    the merged document, no per-field wiring is needed: a key present in the YAML is
    overridable here. Callers that want the robot's own defaults pass ``overrides=None``.

    Args:
        name (str): Robot name (the YAML stem under ``configs/robot/``).
        overrides (dict | None): Nested override document deep-merged over the YAML.

    Returns:
        RobotSpec: The parsed, structured spec (with overrides applied if given).
    """
    path = os.path.join(_ROBOT_CFG_DIR, f"{name}.yaml")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    if overrides:
        data = deep_merge(data, overrides)
    return RobotSpec(name, data)
