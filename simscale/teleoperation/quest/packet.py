"""Quest controller packet: 12 floats per hand, left then right. Optional SDK imports stay lazy.

Ported from romoya-issac-arena's ``teleop/quest.py`` and widened from 10 to 12 floats per
hand with the primary (A/X) and secondary (B/Y) buttons. The packet is also the unit the
controller log stores, so a logged session replays through the same decoder.
"""

import importlib.util
import sys

import numpy as np

from .clutch import ControllerSample, Pose

SIDES = ("left", "right")
PACKET_FIELDS = ("x", "y", "z", "qx", "qy", "qz", "qw", "valid", "squeeze", "trigger", "primary", "secondary")
WIDTH = len(PACKET_FIELDS)
PACKET_SIZE = 2 * WIDTH


def empty_packet():
    """The packet of two untracked controllers with no buttons pressed."""
    packet = np.zeros(PACKET_SIZE, dtype=np.float32)
    packet[6] = packet[WIDTH + 6] = 1.0
    return packet


def as_packet(values):
    """A float32 ``(24,)`` array from a torch tensor, numpy array or sequence; None is the empty packet."""
    if values is None:
        return empty_packet()
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    packet = np.asarray(values, dtype=np.float32).reshape(-1)
    if packet.shape != (PACKET_SIZE,):
        raise ValueError(f"Quest packet has {packet.size} fields; expected {PACKET_SIZE}")
    return packet


def encode_packet(samples):
    """Inverse of :func:`decode_packet` for sources that produce samples: ``{side: ControllerSample}``."""
    packet = empty_packet()
    for index, side in enumerate(SIDES):
        sample = samples[side]
        start = index * WIDTH
        if sample.valid:
            packet[start : start + 3] = sample.pose.position_m
            packet[start + 3 : start + 7] = sample.pose.orientation_xyzw
        packet[start + 7 : start + 12] = (
            float(sample.valid), sample.squeeze, sample.trigger, sample.primary, sample.secondary
        )
    return packet


def decode_packet(values):
    """``{side: ControllerSample}`` from a packet; buttons survive a tracking loss.

    A hand whose values are not a valid sample (nonfinite, buttons outside [0, 1]) decodes as
    an untracked controller with no buttons pressed.
    """
    packet = as_packet(values).tolist()
    result = {}
    for index, side in enumerate(SIDES):
        v = packet[index * WIDTH : (index + 1) * WIDTH]
        try:
            valid = v[7] > 0.5
            result[side] = ControllerSample(
                Pose(tuple(v[:3]), tuple(v[3:7])) if valid else None, valid, v[8], v[9], v[10], v[11]
            )
        except ValueError:
            result[side] = ControllerSample()
    return result


def ensure_isaacteleop():
    """Make ``isaacteleop`` importable; call inside Kit.

    Isaac Sim ships it only inside the isaacsim.replicator.teleop extension's pip prebundle,
    which is not on the path unless that extension (and its dependencies) loads.
    """
    if importlib.util.find_spec("isaacteleop") is not None:
        return
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    paths = [e["path"] for e in manager.get_extensions() if e["name"] == "isaacsim.replicator.teleop"]
    if not paths:
        raise ImportError("isaacteleop needs Isaac Sim's isaacsim.replicator.teleop extension, which Kit cannot find")
    sys.path.append(f"{paths[0]}/pip_prebundle")


def build_pipeline(*, orientation_source="grip"):
    """The isaacteleop pipeline that emits one packet per frame, including tracking validity.

    Unlike an SE3-only pipeline, this emits an explicit invalid packet when tracking
    disappears. No private device/lifecycle fields are read.
    """
    if orientation_source not in ("aim", "grip"):
        raise ValueError("Orientation source must be aim or grip")
    ensure_isaacteleop()
    from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
    from isaacteleop.retargeting_engine.interface import (
        BaseRetargeter,
        OptionalType,
        OutputCombiner,
        TensorGroupType,
        ValueInput,
    )
    from isaacteleop.retargeting_engine.tensor_types import (
        ControllerInput,
        DLDataType,
        NDArrayType,
        TransformMatrix,
    )
    from isaacteleop.retargeting_engine.tensor_types import (
        ControllerInputIndex as I,
    )

    class ControllerPacket(BaseRetargeter):
        def input_spec(self):
            return {side: OptionalType(ControllerInput()) for side in SIDES}

        def output_spec(self):
            return {
                "output": TensorGroupType(
                    "packet",
                    [NDArrayType("values", shape=(PACKET_SIZE,), dtype=DLDataType.FLOAT, dtype_bits=32)],
                )
            }

        def _compute_fn(self, inputs, outputs, context):
            packet = empty_packet()
            for index, side in enumerate(SIDES):
                controller = inputs[side]
                if controller is None or controller.is_none:
                    continue
                start = index * WIDTH
                packet[start : start + 3] = controller[I.GRIP_POSITION]
                orientation_index = I.AIM_ORIENTATION if orientation_source == "aim" else I.GRIP_ORIENTATION
                packet[start + 3 : start + 7] = controller[orientation_index]
                valid = bool(controller[I.GRIP_IS_VALID])
                if orientation_source == "aim":
                    valid = valid and bool(controller[I.AIM_IS_VALID])
                packet[start + 7] = float(valid)
                packet[start + 8] = controller[I.SQUEEZE_VALUE]
                packet[start + 9] = controller[I.TRIGGER_VALUE]
                packet[start + 10] = controller[I.PRIMARY_CLICK]
                packet[start + 11] = controller[I.SECONDARY_CLICK]
            outputs["output"][0] = packet

    controllers = ControllersSource(name="controllers")
    world_anchor = ValueInput("world_T_anchor", TransformMatrix())
    transformed = controllers.transformed(world_anchor.output(ValueInput.VALUE))
    packet = ControllerPacket(name="simscale_quest_controllers").connect(
        {
            "left": transformed.output(ControllersSource.LEFT),
            "right": transformed.output(ControllersSource.RIGHT),
        }
    )
    return OutputCombiner({"action": packet.output("output")})
