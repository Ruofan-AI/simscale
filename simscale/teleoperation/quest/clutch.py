"""Simulator-independent relative pose mapping, ported from romoya-issac-arena; quaternions are XYZW."""

from dataclasses import dataclass
from math import isfinite, sqrt


def multiply(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return (
        w * X + x * W + y * Z - z * Y,
        w * Y - x * Z + y * W + z * X,
        w * Z + x * Y - y * X + z * W,
        w * W - x * X - y * Y - z * Z,
    )


@dataclass(frozen=True)
class Pose:
    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]

    def __post_init__(self):
        if len(self.position_m) != 3 or len(self.orientation_xyzw) != 4:
            raise ValueError("Pose requires three positions and an XYZW quaternion")
        if not all(isfinite(v) for v in (*self.position_m, *self.orientation_xyzw)):
            raise ValueError("Pose must be finite")
        norm = sqrt(sum(v * v for v in self.orientation_xyzw))
        if norm < 1e-6:
            raise ValueError("Pose quaternion must be nonzero")
        object.__setattr__(self, "orientation_xyzw", tuple(v / norm for v in self.orientation_xyzw))


@dataclass(frozen=True)
class ControllerSample:
    pose: Pose | None = None
    valid: bool = False
    squeeze: float = 0.0
    trigger: float = 0.0
    primary: float = 0.0  # A on the right controller, X on the left
    secondary: float = 0.0  # B on the right controller, Y on the left

    def __post_init__(self):
        if not all(isfinite(v) and 0 <= v <= 1 for v in (self.squeeze, self.trigger, self.primary, self.secondary)):
            raise ValueError("Controller buttons must be finite values in [0, 1]")
        if self.valid and self.pose is None:
            raise ValueError("Valid tracking requires a pose")


@dataclass(frozen=True)
class Target:
    pose: Pose | None
    gripper_closed: bool


class ArmClutch:
    """Each squeeze anchors controller motion to the measured tool pose.

    Tracking loss/pause requires release before another squeeze can move the arm.
    Position stays relative. Aligned orientation follows the controller aim frame;
    the downstream Cartesian/joint rate limits govern initial alignment motion.
    """

    def __init__(
        self, gain=0.7, max_translation_m=0.45, *, orientation_mode="relative", aim_to_tcp_xyzw=None
    ):
        if not isfinite(gain) or gain <= 0 or not isfinite(max_translation_m) or max_translation_m <= 0:
            raise ValueError("Gain and translation bound must be finite and positive")
        self.gain, self.max_translation_m = gain, max_translation_m
        if orientation_mode not in ("relative", "aligned"):
            raise ValueError("Unknown orientation mode")
        if orientation_mode == "aligned" and aim_to_tcp_xyzw is None:
            raise ValueError("Aligned control requires a robot-specific aim-to-TCP rotation")
        self.orientation_mode = orientation_mode
        self.aim_to_tcp_xyzw = (
            Pose((0, 0, 0), aim_to_tcp_xyzw).orientation_xyzw if aim_to_tcp_xyzw is not None else None
        )
        self.reset()

    def reset(self, *, gripper_closed=False):
        self.controller_anchor = self.tool_anchor = None
        self.release_required = True
        self.gripper_closed = gripper_closed

    def update(self, sample: ControllerSample, tool: Pose, *, active: bool) -> Target:
        if not active or not sample.valid:
            self.reset(gripper_closed=self.gripper_closed)
            return Target(None, self.gripper_closed)
        if sample.squeeze < 0.35:
            self.release_required = False
            self.controller_anchor = self.tool_anchor = None
        if self.release_required:
            return Target(None, self.gripper_closed)
        if sample.trigger > 0.6:
            self.gripper_closed = True
        elif sample.trigger < 0.4:
            self.gripper_closed = False
        if sample.squeeze < 0.55 and self.controller_anchor is None:
            return Target(None, self.gripper_closed)
        if self.controller_anchor is None:
            self.controller_anchor, self.tool_anchor = sample.pose, tool
        delta = tuple(
            self.gain * (a - b)
            for a, b in zip(sample.pose.position_m, self.controller_anchor.position_m, strict=True)
        )
        length = sqrt(sum(v * v for v in delta))
        scale = min(1.0, self.max_translation_m / max(length, 1e-12))
        position = tuple(a + b * scale for a, b in zip(self.tool_anchor.position_m, delta, strict=True))
        if self.orientation_mode == "aligned":
            orientation = multiply(sample.pose.orientation_xyzw, self.aim_to_tcp_xyzw)
        else:
            x, y, z, w = self.controller_anchor.orientation_xyzw
            rotation = multiply(sample.pose.orientation_xyzw, (-x, -y, -z, w))
            orientation = multiply(rotation, self.tool_anchor.orientation_xyzw)
        return Target(Pose(position, orientation), self.gripper_closed)
