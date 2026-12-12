"""Robot registry: a robot name selects its YAML and the module that builds its articulations.

``configs/robot/<name>.yaml`` holds the spec. The builder module exposes
``build_articulations(spec) -> {scene name: ArticulationCfg}``, one entry per
``articulations:`` key. :func:`build_articulations` checks the result against the
manipulator table before any scene is created.
"""

import importlib
import re

ROBOTS = {
    "yam": "simscale.robot.yam.yam",
    "openarm": "simscale.robot.openarm.openarm",
}


def _gain(value, joint: str):
    """Resolve an actuator stiffness or damping for one joint, or None if unset."""
    if isinstance(value, dict):
        return next((v for expr, v in value.items() if re.fullmatch(expr, joint)), None)
    return value


def check_drives(spec, articulation_cfgs: dict) -> None:
    """Fail unless every joint in the manipulator table has an explicit drive.

    Each joint must match exactly one actuator, and that actuator must give it a
    stiffness and a damping. A joint left to the USD's authored drive would run on
    whatever units the asset was authored in (OpenArm's are per degree).
    """
    if set(articulation_cfgs) != set(spec.articulations):
        raise ValueError(f"{spec.name} built articulations {sorted(articulation_cfgs)}, "
                         f"expected {sorted(spec.articulations)}")
    problems = []
    for manipulator in spec.manipulators:
        actuators = articulation_cfgs[manipulator.articulation].actuators
        for joint in manipulator.joints:
            owners = [name for name, actuator in actuators.items()
                      if any(re.fullmatch(expr, joint) for expr in actuator.joint_names_expr)]
            if len(owners) != 1:
                problems.append(f"{joint}: matched by actuators {owners}")
                continue
            actuator = actuators[owners[0]]
            for field in ("stiffness", "damping"):
                if _gain(getattr(actuator, field), joint) is None:
                    problems.append(f"{joint}: actuator {owners[0]} has no {field}")
    if problems:
        raise ValueError(f"{spec.name} drives are incomplete:\n  " + "\n  ".join(problems))


def build_articulations(spec) -> dict:
    """Build and check the Isaac Lab articulation configs for a :class:`RobotSpec`."""
    cfgs = importlib.import_module(ROBOTS[spec.name]).build_articulations(spec)
    check_drives(spec, cfgs)
    return cfgs
