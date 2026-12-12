"""Input sources for the Quest teleop loop: the headset, a scripted motion, and a replayed log."""

import math
from functools import partial

from .clutch import ControllerSample, Pose
from .loop import Command, ControllerLog, InputSource, Outcome, SourceTick
from .packet import SIDES, build_pipeline, encode_packet, ensure_isaacteleop
from .session import SessionControl


def synthetic_samples(step):
    """arena's validation motion: squeeze at 120, slide 4 cm along +x, release at 430.

    The trigger closes both grippers from step 250 to 350 so the gripper column is exercised.
    """
    displacement = min(0.04, max(0.0, (step - 150) / 250) * 0.04)
    squeeze = 1.0 if 120 <= step < 430 else 0.0
    trigger = 1.0 if 250 <= step < 350 else 0.0
    return {
        side: ControllerSample(Pose((displacement, 0.0, 0.0), (0, 0, 0, 1)), True, squeeze, trigger)
        for side in SIDES
    }


class SyntheticSource(InputSource):
    """Active from the start: START at tick 0, the motion for ``length`` ticks, then SAVE, then QUIT."""

    def __init__(self, length=600):
        self.length, self.index = length, 0

    def poll(self, env):
        index = self.index
        self.index += 1
        commands = {0: (Command.START,), self.length: (Command.SAVE,)}.get(index, ())
        if index > self.length:
            commands = (Command.QUIT,)
        return SourceTick(encode_packet(synthetic_samples(index)), True, False, commands)


class LogSource(InputSource):
    """Replays a controller log tick by tick, then quits. ``meta`` must match the logged settings."""

    live = False

    def __init__(self, path, meta):
        log = ControllerLog.load(path)
        mismatched = {key: {"logged": log.meta.get(key), "now": value}
                      for key, value in meta.items() if log.meta.get(key) != value}
        if mismatched:
            raise ValueError(f"Controller log {path} was recorded with other settings: {mismatched}")
        self.ticks = iter(log.ticks)
        print(f"[quest] replaying {len(log.ticks)} ticks from {path}", flush=True)

    def poll(self, env):
        return next(self.ticks, SourceTick(None, False, False, (Command.QUIT,)))


def xr_anchor(env, yaw_deg):
    """XR anchor ``(position, xyzw)``: the robot root lowered 0.15 m, yawed by the root yaw plus ``yaw_deg``."""
    articulation = next(iter(env.robot.spec.articulations))
    x, y, z, qx, qy, qz, qw = env.scene[articulation].data.root_link_pose_w.torch[0].tolist()
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)) + math.radians(yaw_deg)
    return (x, y, z - 0.15), (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


class QuestSource(InputSource):
    """Quest controllers through isaacteleop and Kit's XR bridge; CloudXR runs outside this process.

    The headset's Play/Pause/Reset gate stepping through arena's :class:`SessionControl`.
    START also requests the session to run, so the operator need not reach the headset.
    """

    def __init__(self, env, *, anchor_yaw_deg=0.0, on_first_packet=lambda: None):
        ensure_isaacteleop()
        from isaaclab_teleop import (
            CLOUDXR_JS_ENV,
            IsaacTeleopCfg,
            XrCfg,
            create_isaac_teleop_device,
            poll_control_events,
        )

        self._poll_control_events = poll_control_events
        position, rotation = xr_anchor(env, anchor_yaw_deg)
        print(f"[quest] XR anchor position {position} xyzw {rotation}", flush=True)
        self.device = create_isaac_teleop_device(
            IsaacTeleopCfg(
                pipeline_builder=partial(build_pipeline, orientation_source="grip"),
                sim_device=str(env.device),
                xr_cfg=XrCfg(anchor_pos=position, anchor_rot=rotation, near_plane=0.02),
                app_name="SimscaleQuest",
            ),
            cloudxr_env_file=str(CLOUDXR_JS_ENV),
            auto_launch_cloudxr=False,
            use_kit_xr_bridge=True,
        )
        self.device.__enter__()
        self.control = SessionControl(active=False)
        self.on_first_packet = on_first_packet
        self.packets = 0

    def poll(self, env):
        packet = self.device.advance()
        if packet is not None:
            if self.packets == 0:
                print("[quest] first XR controller packet", flush=True)
                self.on_first_packet()
            self.packets += 1
        headset_reset = self.control.update(self._poll_control_events(self.device))
        return SourceTick(packet, self.control.active, headset_reset)

    def on_outcome(self, command, outcome, tick):
        if outcome is Outcome.STARTED:
            self.control.start(self.device)
        elif outcome in (Outcome.SAVED, Outcome.DISCARDED, Outcome.RESET):
            if tick.headset_reset:
                self.control.reset(self.device)  # an operator Reset pauses, as in arena
            else:
                self.control.reset(self.device, continue_running=self.control.active)

    def close(self):
        self.device.__exit__(None, None, None)
