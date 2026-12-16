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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .packet import PACKET_SIZE, as_packet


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

