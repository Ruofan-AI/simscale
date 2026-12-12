"""The Quest teleop session: input ticks, operator commands, recording phases and the tick loop.

Each tick an input source yields a :class:`SourceTick`: the 24-float controller packet, the
headset session flags and any commands. The loop logs it, decodes the packet, turns button
rising edges into commands and applies them to the :class:`TeleopSession` state machine.
Nothing that affects an action reads the wall clock, so replaying the controller log
through :class:`~simscale.teleoperation.quest.sources.LogSource` reproduces the recorded
actions.

Phases:

* IDLE: the scene stays at its post-reset state. Physics does not step; the app renders.
* RECORDING: the env steps through the recorder wrapper on every tick where the headset
  session is active.
* STOPPED: the session is over.

Every recorded episode therefore starts at a post-reset state with freshly restarted
actuators, which is the state replay reconstructs.
"""

import enum
import json
import os
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .packet import PACKET_SIZE, as_packet, decode_packet


class Phase(enum.Enum):
    IDLE = "idle"
    RECORDING = "recording"
    STOPPED = "stopped"


class Command(enum.Enum):
    START = "start"      # right A, key A
    SAVE = "save"        # right B, key B
    DISCARD = "discard"  # left X, key X, headset Reset
    QUIT = "quit"        # key Q, SIGINT, SIGTERM


class Outcome(enum.Enum):
    STARTED = "started"
    SAVED = "saved"
    NOT_SUCCESSFUL = "not saved: the task is not successful (pass --save-failures to keep failures)"
    DISCARDED = "discarded"
    RESET = "reset"
    IGNORED = "ignored"
    STOPPED = "stopped"


# (controller side, button) -> command. Left Y is unassigned.
BUTTON_COMMANDS = {
    ("right", "primary"): Command.START,
    ("right", "secondary"): Command.SAVE,
    ("left", "primary"): Command.DISCARD,
}


class ButtonEdges:
    """Commands from buttons that went down this tick; a held button issues one command."""

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.pressed = {key: False for key in BUTTON_COMMANDS}

    def update(self, samples):
        commands = []
        for (side, button), command in BUTTON_COMMANDS.items():
            down = getattr(samples[side], button) > self.threshold
            if down and not self.pressed[(side, button)]:
                commands.append(command)
            self.pressed[(side, button)] = down
        return commands


class TeleopSession:
    """Recording phases driven by operator commands.

    ``recorder`` is a :class:`~simscale.teleoperation.TeleopManagerWrapper` (start_recording,
    save_trajectory and reset_task; the last two reset the env). ``is_success`` reports the
    task's success now. ``on_reset`` runs after every env reset.
    """

    def __init__(self, recorder, is_success, *, save_failures=False, on_reset=lambda: None):
        self.recorder, self.is_success = recorder, is_success
        self.save_failures, self.on_reset = save_failures, on_reset
        self.phase = Phase.IDLE
        self.saved = self.discarded = 0

    def apply(self, command):
        if self.phase is Phase.STOPPED:
            return Outcome.IGNORED
        recording = self.phase is Phase.RECORDING
        if command is Command.QUIT:
            self.discarded += recording
            self.phase = Phase.STOPPED
            return Outcome.STOPPED
        if command is Command.START:
            if recording:
                return Outcome.IGNORED
            self.recorder.start_recording()
            self.phase = Phase.RECORDING
            return Outcome.STARTED
        if command is Command.SAVE:
            if not recording:
                return Outcome.IGNORED
            if not (self.save_failures or self.is_success()):
                return Outcome.NOT_SUCCESSFUL
            self.recorder.save_trajectory()
            self.saved += 1
            self._after_reset()
            return Outcome.SAVED
        if command is Command.DISCARD:
            self.recorder.reset_task()
            self.discarded += recording
            self._after_reset()
            return Outcome.DISCARDED if recording else Outcome.RESET
        raise ValueError(f"Unknown command {command!r}")

    def _after_reset(self):
        self.phase = Phase.IDLE
        self.on_reset()


@dataclass(frozen=True)
class SourceTick:
    """One tick of operator input.

    Attributes:
        packet: float32 ``(24,)`` controller packet (see ``packet.PACKET_FIELDS``), left then
            right. Sources that produce samples build it with ``packet.encode_packet``.
        active: Whether the headset session runs. RECORDING steps physics only while True.
        headset_reset: The operator pressed Reset in the headset (applied as DISCARD).
        commands: Commands issued this tick besides the controller buttons.
    """

    packet: np.ndarray
    active: bool
    headset_reset: bool = False
    commands: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "packet", as_packet(self.packet))


class InputSource:
    """Base of every input source. Subclasses implement :meth:`poll`.

    ``live`` sources accept the desktop keyboard's A/B/X; a replayed log does not.
    """

    live = True

    def poll(self, env) -> SourceTick:
        raise NotImplementedError

    def on_outcome(self, command, outcome, tick) -> None:
        """Called after each applied command, with the tick that carried it. A task termination
        arrives as DISCARD on the tick whose step terminated."""

    def close(self) -> None:
        pass


@dataclass
class ControllerLog:
    """Every tick's input, saved as npz; ``meta`` holds the settings a replay must match."""

    meta: dict
    ticks: list = field(default_factory=list)

    def append(self, tick):
        self.ticks.append(tick)

    def save(self, path):
        path = Path(path)
        temporary = path.with_name(path.name + ".tmp.npz")
        np.savez(
            temporary,
            packet=np.asarray([t.packet for t in self.ticks], dtype=np.float32).reshape(-1, PACKET_SIZE),
            active=np.asarray([t.active for t in self.ticks], dtype=bool),
            headset_reset=np.asarray([t.headset_reset for t in self.ticks], dtype=bool),
            commands=np.asarray([",".join(c.value for c in t.commands) for t in self.ticks], dtype=str),
            meta=np.asarray(json.dumps(self.meta, sort_keys=True)),
        )
        os.replace(temporary, path)

    @staticmethod
    def load(path):
        with np.load(path) as data:
            ticks = [
                SourceTick(packet, bool(active), bool(reset), tuple(Command(c) for c in str(commands).split(",") if c))
                for packet, active, reset, commands in zip(
                    data["packet"], data["active"], data["headset_reset"], data["commands"], strict=True
                )
            ]
            return ControllerLog(json.loads(str(data["meta"])), ticks)


def actuator_state(env):
    """Per calibrated arm: the endpoint stream's phase and how far its endpoint is from the joints."""
    state = {}
    for name in env.robot.spec.articulations:
        asset = env.scene[name]
        joint_pos = asset.data.joint_pos.torch[0].cpu().numpy()
        for key, actuator in asset.actuators.items():
            streams = getattr(actuator, "streams", None)
            if not streams:
                continue
            stream = streams[0]
            measured = joint_pos[np.asarray(actuator.joint_indices)][actuator._order]
            state[f"{name}/{key}"] = {
                "tick": int(stream.tick),
                "tick_mod_decimation": int(stream.tick % stream.decimation),
                "endpoint_minus_joints_max_abs": float(np.abs(stream.previous_endpoint - measured).max()),
                "response_updates": int(stream.response.updates),
            }
    return state


def fired_terminations(env):
    """Names of the termination terms that fired on env 0's last step."""
    manager = env.termination_manager
    return [name for name in manager.active_terms if bool(manager.get_term(name)[0])]


def run_session(env, wrapper, driver, source, *, log, output_dir, log_name, keyboard=None,
                steps=0, save_failures=False, is_running=lambda: True):
    """Run ticks until QUIT, the end of a replayed log, ``steps`` stepped ticks, or the app closes.

    ``keyboard`` is a list the Kit keyboard callback appends commands to. Returns a summary.
    """
    import torch

    output_dir = Path(output_dir)
    log_path = output_dir / log_name
    status_path = output_dir / "status.json"
    session = TeleopSession(
        wrapper, lambda: bool(env.get_task_success()[0]), save_failures=save_failures, on_reset=driver.reset
    )
    edges = ButtonEdges()
    keyboard = keyboard if keyboard is not None else []
    stepped_at, work_ms = deque(maxlen=120), deque(maxlen=120)
    tracking = {"left": 0, "right": 0}
    ticks = count = 0
    last_status = 0.0
    step_dt = float(env.step_dt)

    def status():
        hz = (len(stepped_at) - 1) / (stepped_at[-1] - stepped_at[0]) if len(stepped_at) > 1 else 0.0
        return {
            "phase": session.phase.value, "active": bool(tick.active), "ticks": ticks, "steps": count,
            "control_hz": hz, "tick_work_ms_mean": float(np.mean(work_ms)) if work_ms else 0.0,
            "tick_work_ms_max": float(np.max(work_ms)) if work_ms else 0.0,
            "tracking_samples": dict(tracking), "episodes_saved": session.saved,
            "episodes_discarded": session.discarded,
        }

    def write_status():
        temporary = status_path.with_name("status.json.tmp")
        temporary.write_text(json.dumps(status()) + "\n")
        temporary.replace(status_path)

    tick = SourceTick(None, False)
    try:
        while session.phase is not Phase.STOPPED and is_running():
            started = time.monotonic()
            tick = source.poll(env)
            keys = tuple(keyboard)
            keyboard.clear()
            if not source.live:
                keys = tuple(k for k in keys if k is Command.QUIT)
            tick = replace(tick, commands=(*tick.commands, *keys))
            log.append(tick)
            ticks += 1
            samples = decode_packet(tick.packet)
            for side, sample in samples.items():
                tracking[side] += int(sample.valid)
            commands = [*edges.update(samples), *tick.commands]
            if tick.headset_reset:
                commands.append(Command.DISCARD)
            for command in commands:
                outcome = session.apply(command)
                print(f"[quest] tick {ticks - 1} step {count}: {command.value} -> {outcome.value}", flush=True)
                source.on_outcome(command, outcome, tick)
                if outcome is Outcome.STARTED:
                    print("[quest] actuator state at start_recording: "
                          + json.dumps(actuator_state(env), sort_keys=True), flush=True)
                if outcome is Outcome.SAVED:
                    log.save(log_path)
                if outcome is Outcome.NOT_SUCCESSFUL:
                    print("[quest] task stages: " + json.dumps(env.get_current_task_info()["intermediate_success"]),
                          flush=True)
            if session.phase is Phase.STOPPED or (steps and count >= steps):
                break
            stepping = session.phase is Phase.RECORDING and tick.active
            # no_grad, not inference_mode: tensors created here survive into later resets.
            with torch.no_grad():
                driver.update(samples, active=stepping)
                if stepping:
                    _, _, terminated, truncated, _ = wrapper.step(driver.actions)
                    count += 1
                    if bool(terminated.any() or truncated.any()):
                        # A failure term (an object off the table) reset the env inside step.
                        outcome = session.apply(Command.DISCARD)
                        print(f"[quest] tick {ticks - 1} step {count}: task terminated by "
                              f"{fired_terminations(env)} -> {outcome.value}", flush=True)
                        source.on_outcome(Command.DISCARD, outcome, tick)
                else:
                    env.sim.render()
            now = time.monotonic()
            work_ms.append(1000.0 * (now - started))
            if stepping:
                stepped_at.append(now)
            else:
                stepped_at.clear()
            if now - last_status > 1.0:
                write_status()
                last_status = now
            time.sleep(max(0.0, step_dt - (time.monotonic() - started)))
    except KeyboardInterrupt:
        print("[quest] interrupted; discarding the episode in progress", flush=True)
    finally:
        session.apply(Command.QUIT)
        log.save(log_path)
        write_status()
    return status()
