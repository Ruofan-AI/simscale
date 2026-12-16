"""GPU-free tests of the Quest teleop front end: clutch, packet, buttons and the recording session.

    .venv/bin/python -m unittest discover -s tests -v
"""

import math
import types
import unittest

import numpy as np
import torch

from simscale.teleoperation.quest.clutch import ArmClutch, ControllerSample, Pose
from simscale.teleoperation.quest.loop import Command, Outcome, Phase, TeleopSession
from simscale.teleoperation.quest.packet import decode_packet, encode_packet

IDENTITY = (0.0, 0.0, 0.0, 1.0)


def sample(x=0.0, squeeze=0.0, trigger=0.0, primary=0.0, secondary=0.0, quat=IDENTITY):
    return ControllerSample(Pose((x, 0.0, 0.0), quat), True, squeeze, trigger, primary, secondary)


def hands(left=None, right=None):
    return {"left": left or sample(), "right": right or sample()}


class ClutchTest(unittest.TestCase):
    def test_squeeze_moves_the_tool_by_the_controller_motion(self):
        clutch, tool = ArmClutch(gain=1.0), Pose((0.5, 0.2, 1.0), IDENTITY)
        clutch.update(sample(0.0, squeeze=0.0), tool, active=True)  # release first
        self.assertIsNone(clutch.update(sample(0.0, squeeze=0.0), tool, active=True).pose)
        clutch.update(sample(0.10, squeeze=1.0), tool, active=True)  # anchor at x = 0.10
        target = clutch.update(sample(0.15, squeeze=1.0), tool, active=True)
        self.assertAlmostEqual(target.pose.position_m[0], 0.55)

    def test_a_squeeze_held_through_a_reset_needs_a_release(self):
        clutch, tool = ArmClutch(gain=1.0), Pose((0, 0, 0), IDENTITY)
        self.assertIsNone(clutch.update(sample(0.1, squeeze=1.0), tool, active=True).pose)
        clutch.update(sample(0.1, squeeze=0.0), tool, active=True)
        self.assertIsNotNone(clutch.update(sample(0.1, squeeze=1.0), tool, active=True).pose)

    def test_translation_is_bounded(self):
        clutch, tool = ArmClutch(gain=1.0, max_translation_m=0.45), Pose((0, 0, 0), IDENTITY)
        clutch.update(sample(0.0), tool, active=True)
        clutch.update(sample(0.0, squeeze=1.0), tool, active=True)
        self.assertAlmostEqual(clutch.update(sample(1.0, squeeze=1.0), tool, active=True).pose.position_m[0], 0.45)

    def test_relative_rotation_is_applied_to_the_tool(self):
        clutch = ArmClutch(gain=1.0)
        tool = Pose((0, 0, 0), (0.0, 0.0, math.sin(0.3), math.cos(0.3)))  # yaw 0.6 rad
        clutch.update(sample(), tool, active=True)
        clutch.update(sample(squeeze=1.0), tool, active=True)
        turned = (0.0, 0.0, math.sin(0.1), math.cos(0.1))  # controller yawed 0.2 rad
        quat = clutch.update(sample(squeeze=1.0, quat=turned), tool, active=True).pose.orientation_xyzw
        self.assertAlmostEqual(2 * math.atan2(quat[2], quat[3]), 0.8, places=6)

    def test_trigger_hysteresis(self):
        clutch, tool = ArmClutch(), Pose((0, 0, 0), IDENTITY)
        clutch.update(sample(), tool, active=True)
        closed = [clutch.update(sample(trigger=t), tool, active=True).gripper_closed for t in (0.7, 0.5, 0.3, 0.5)]
        self.assertEqual(closed, [True, True, False, False])


class PacketTest(unittest.TestCase):
    def test_round_trip_keeps_buttons_and_pose(self):
        samples = hands(sample(0.3, 0.8, 0.1, primary=1.0), sample(-0.2, secondary=1.0))
        decoded = decode_packet(encode_packet(samples))
        self.assertEqual(decoded["left"].primary, 1.0)
        self.assertEqual(decoded["right"].secondary, 1.0)
        self.assertAlmostEqual(decoded["left"].pose.position_m[0], 0.3, places=6)
        self.assertAlmostEqual(decoded["left"].squeeze, 0.8, places=6)

    def test_untracked_and_malformed_hands_decode_untracked(self):
        packet = encode_packet(hands())
        packet[7] = 0.0  # left not tracked
        packet[12 + 8] = 2.0  # right squeeze out of range
        decoded = decode_packet(packet)
        self.assertFalse(decoded["left"].valid)
        self.assertEqual(decoded["right"], ControllerSample())

    def test_wrong_width_is_rejected(self):
        with self.assertRaises(ValueError):
            decode_packet(np.zeros(20))


class FakeRecorder:
    def __init__(self, env):
        self.env, self.calls = env, []

    def start_recording(self):
        self.calls.append("start")

    def save_trajectory(self):
        self.calls.append("save")
        self.env.resets += 1

    def reset_task(self):
        self.calls.append("reset")
        self.env.resets += 1

    def step(self, actions):
        self.env.steps += 1
        self.env.actions.append(actions.clone())
        done = torch.tensor([self.env.steps in self.env.terminate_at])
        return None, None, done, torch.tensor([False]), {}


def fake_env(success=True, terminate_at=()):
    env = types.SimpleNamespace(step_dt=0.0, steps=0, resets=0, renders=0, actions=[], terminate_at=set(terminate_at),
                                robot=types.SimpleNamespace(spec=types.SimpleNamespace(articulations={})))
    env.termination_manager = types.SimpleNamespace(
        active_terms=["pot_below_table"], get_term=lambda name: torch.tensor([env.steps in env.terminate_at]))
    env.get_task_success = lambda: torch.tensor([success])
    env.get_current_task_info = lambda: {"intermediate_success": {"task_success": success}}
    env.sim = types.SimpleNamespace(render=lambda: setattr(env, "renders", env.renders + 1))
    return env


class SessionTest(unittest.TestCase):
    def test_session_state_machine_ignores_out_of_phase_commands(self):
        env = fake_env()
        session = TeleopSession(FakeRecorder(env), lambda: True)
        self.assertIs(session.apply(Command.SAVE), Outcome.IGNORED)
        self.assertIs(session.apply(Command.START), Outcome.STARTED)
        self.assertIs(session.apply(Command.START), Outcome.IGNORED)
        self.assertIs(session.apply(Command.QUIT), Outcome.STOPPED)
        self.assertIs(session.phase, Phase.STOPPED)
        self.assertEqual(session.discarded, 1)


if __name__ == "__main__":
    unittest.main()
