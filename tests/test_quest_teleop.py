"""GPU-free tests of the Quest teleop front end: clutch, packet, buttons and the recording session.

    .venv/bin/python -m unittest discover -s tests -v
"""

import math
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

from simscale.teleoperation.quest.clutch import ArmClutch, ControllerSample, Pose
from simscale.teleoperation.quest.loop import (
    Command, ControllerLog, InputSource, Outcome, Phase, SourceTick, TeleopSession, run_session,
)
from simscale.teleoperation.quest.packet import PACKET_SIZE, decode_packet, encode_packet
from simscale.teleoperation.quest.sources import LogSource, synthetic_samples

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


class FakeDriver:
    """Writes the left controller's x into the action so tests can see which input stepped."""

    def __init__(self):
        self.actions, self.resets = torch.zeros(1, 2), 0

    def update(self, samples, *, active):
        self.actions[0, 0] = samples["left"].pose.position_m[0] if samples["left"].valid else -1.0

    def reset(self):
        self.resets += 1


class ScriptSource(InputSource):
    def __init__(self, ticks):
        self.ticks, self.outcomes = iter(ticks), []

    def poll(self, env):
        return next(self.ticks, SourceTick(None, True, False, (Command.QUIT,)))

    def on_outcome(self, command, outcome, tick):
        self.outcomes.append((command, outcome))


def tick(x=0.0, active=True, commands=(), **buttons):
    side = {"left": {}, "right": {}}
    for name, value in buttons.items():
        hand, button = name.split("_")
        side[hand][button] = value
    return SourceTick(encode_packet(hands(sample(x, **side["left"]), sample(**side["right"]))), active, False, commands)


def run(ticks, env=None, save_failures=False, directory=None, source=None):
    env = env or fake_env()
    recorder, driver = FakeRecorder(env), FakeDriver()
    with tempfile.TemporaryDirectory() as tmp:
        directory = directory or tmp
        log = ControllerLog({"k": 1})
        summary = run_session(env, recorder, driver, source or ScriptSource(ticks), log=log, output_dir=directory,
                              log_name="log.npz", save_failures=save_failures)
        saved_log = ControllerLog.load(Path(directory) / "log.npz")
    return env, recorder, driver, summary, saved_log


class SessionTest(unittest.TestCase):
    def test_idle_scene_does_not_step(self):
        env, recorder, *_ = run([tick(0.1), tick(0.2), tick(0.3)])
        self.assertEqual(env.steps, 0)
        self.assertEqual(env.renders, 3)
        self.assertEqual(recorder.calls, [])

    def test_buttons_start_save_and_discard(self):
        ticks = [tick(right_primary=1.0), tick(0.1), tick(0.2, right_secondary=1.0),  # episode 1 saved
                 tick(right_primary=1.0), tick(0.3), tick(left_primary=1.0)]        # episode 2 discarded
        env, recorder, driver, summary, _ = run(ticks)
        self.assertEqual(recorder.calls, ["start", "save", "start", "reset"])
        self.assertEqual((summary["episodes_saved"], summary["episodes_discarded"]), (1, 1))
        # Steps happen only while recording: the start ticks and the motion between.
        self.assertEqual([a[0, 0].item() for a in env.actions], [0.0, pytest_approx(0.1), 0.0, pytest_approx(0.3)])
        self.assertEqual(driver.resets, 2)

    def test_a_held_button_issues_one_command(self):
        _, recorder, *_ = run([tick(right_primary=1.0)] * 3 + [tick(right_secondary=1.0)])
        self.assertEqual(recorder.calls, ["start", "save"])

    def test_unsuccessful_save_is_refused_unless_failures_are_kept(self):
        ticks = [tick(commands=(Command.START,)), tick(commands=(Command.SAVE,))]
        _, recorder, *_ = run(ticks, env=fake_env(success=False))
        self.assertEqual(recorder.calls, ["start"])
        _, recorder, *_ = run(ticks, env=fake_env(success=False), save_failures=True)
        self.assertEqual(recorder.calls, ["start", "save"])

    def test_paused_headset_holds_physics(self):
        env, *_ = run([tick(commands=(Command.START,)), tick(active=False), tick(active=False), tick()])
        self.assertEqual(env.steps, 2)

    def test_termination_discards_the_episode(self):
        env, recorder, _, summary, _ = run([tick(commands=(Command.START,)), tick(), tick(), tick()],
                                          env=fake_env(terminate_at={2}))
        self.assertEqual(recorder.calls, ["start", "reset"])
        self.assertEqual(env.steps, 2)  # IDLE after the discard
        self.assertEqual(summary["episodes_discarded"], 1)

    def test_source_hears_a_termination_and_a_later_save_keeps_nothing(self):
        # Gate s2_arm_bands episode 18: the pot fell below the table, then the operator pressed B.
        source = ScriptSource([tick(commands=(Command.START,)), tick(), tick(), tick(commands=(Command.SAVE,))])
        env, recorder, _, summary, _ = run(None, env=fake_env(terminate_at={2}), source=source)
        self.assertEqual(source.outcomes[:3], [(Command.START, Outcome.STARTED), (Command.DISCARD, Outcome.DISCARDED),
                                               (Command.SAVE, Outcome.IGNORED)])
        self.assertEqual(recorder.calls, ["start", "reset"])
        self.assertEqual((summary["episodes_saved"], summary["episodes_discarded"]), (0, 1))

    def test_logged_session_replays_to_the_same_actions(self):
        ticks = [tick(right_primary=1.0), *[tick(0.01 * i) for i in range(5)], tick(left_primary=1.0),
                 tick(commands=(Command.START,)), tick(0.5), tick(commands=(Command.SAVE,))]
        with tempfile.TemporaryDirectory() as tmp:
            env, *_, log = run(ticks, directory=tmp)
            replayed_env = fake_env()
            run_session(replayed_env, FakeRecorder(replayed_env), FakeDriver(),
                        LogSource(Path(tmp) / "log.npz", {"k": 1}), log=ControllerLog({"k": 1}),
                        output_dir=tmp, log_name="replay.npz")
        self.assertEqual(len(log.ticks), len(ticks) + 1)  # the final QUIT tick is logged too
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(env.actions, replayed_env.actions, strict=True)))

    def test_log_settings_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            run([tick()], directory=tmp)
            with self.assertRaises(ValueError):
                LogSource(Path(tmp) / "log.npz", {"k": 2})

    def test_session_state_machine_ignores_out_of_phase_commands(self):
        env = fake_env()
        session = TeleopSession(FakeRecorder(env), lambda: True)
        self.assertIs(session.apply(Command.SAVE), Outcome.IGNORED)
        self.assertIs(session.apply(Command.START), Outcome.STARTED)
        self.assertIs(session.apply(Command.START), Outcome.IGNORED)
        self.assertIs(session.apply(Command.QUIT), Outcome.STOPPED)
        self.assertIs(session.phase, Phase.STOPPED)
        self.assertEqual(session.discarded, 1)


class SyntheticMotionTest(unittest.TestCase):
    def test_synthetic_motion_is_arena_s_validation_motion(self):
        packet = encode_packet(synthetic_samples(400))
        self.assertEqual(packet.shape, (PACKET_SIZE,))
        self.assertAlmostEqual(decode_packet(packet)["left"].pose.position_m[0], 0.04, places=6)


def pytest_approx(value):
    return float(np.float32(value))


if __name__ == "__main__":
    unittest.main()



class LimitedIkTest(unittest.TestCase):
    """The driver's IK step: damped least squares, position first, holding joints at their bounds."""

    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.jacobian = torch.randn(1, 6, 7, generator=generator, dtype=torch.float64)
        self.error = 0.05 * torch.randn(1, 6, generator=generator, dtype=torch.float64)
        self.q = torch.zeros(1, 7, dtype=torch.float64)

    def test_free_joints_reach_the_pose(self):
        from simscale.teleoperation.quest.driver import limited_dls_step

        wide = torch.full_like(self.q, 10.0)
        step = limited_dls_step(self.jacobian, self.error, self.q, -wide, wide)
        reached = (self.jacobian @ step[..., None])[..., 0]
        self.assertLess(float((reached - self.error).norm()), 0.05 * float(self.error.norm()))

    def test_position_comes_first_when_too_few_joints_are_free(self):
        from simscale.teleoperation.quest.driver import limited_dls_step

        # Four joints sit on both of their bounds, so three are left for a 6D error.
        bound = torch.full_like(self.q, 10.0)
        bound[0, 3:] = 0.0
        step = limited_dls_step(self.jacobian, self.error, self.q, -bound, bound)
        self.assertTrue(bool((step[0, 3:] == 0).all()))
        reached = (self.jacobian @ step[..., None])[..., 0]
        self.assertLess(float((reached - self.error)[0, :3].norm()), 0.05 * float(self.error[0, :3].norm()))

    def test_a_joint_at_its_bound_is_held_and_the_others_serve_the_pose(self):
        from simscale.teleoperation.quest.driver import limited_dls_step

        wide = torch.full_like(self.q, 10.0)
        free_step = limited_dls_step(self.jacobian, self.error, self.q, -wide, wide)
        blocked = int(free_step.abs().argmax())
        upper, lower = wide.clone(), -wide.clone()
        (upper if free_step[0, blocked] > 0 else lower)[0, blocked] = 0.0  # the reference sits on its bound
        step = limited_dls_step(self.jacobian, self.error, self.q, lower, upper)
        self.assertEqual(float(step[0, blocked]), 0.0)
        # Six free joints still reach a 6D error (up to the damping).
        reached = (self.jacobian @ step[..., None])[..., 0]
        self.assertLess(float((reached - self.error).norm()), 0.1 * float(self.error.norm()))

    def test_a_large_step_toward_a_bound_is_not_held(self):
        from simscale.teleoperation.quest.driver import limited_dls_step

        # A step that would overshoot a bound still moves the joint; the driver's target clamp
        # stops it at the bound, and from then on the joint is held.
        wide = torch.full_like(self.q, 10.0)
        free_step = limited_dls_step(self.jacobian, self.error, self.q, -wide, wide)
        bound = 0.1 * free_step.abs()
        step = limited_dls_step(self.jacobian, self.error, self.q, -bound, bound)
        torch.testing.assert_close(step, free_step)

    def test_a_joint_outside_its_bounds_may_move_back_in(self):
        from simscale.teleoperation.quest.driver import limited_dls_step

        wide = torch.full_like(self.q, 10.0)
        free_step = limited_dls_step(self.jacobian, self.error, self.q, -wide, wide)
        joint = int(free_step.abs().argmax())
        sign = float(free_step[0, joint].sign())
        lower, upper = -wide.clone(), wide.clone()
        # The joint sits past the bound behind its step: moving along the step goes back inside.
        (lower if sign > 0 else upper)[0, joint] = sign * 0.5
        step = limited_dls_step(self.jacobian, self.error, self.q, lower, upper)
        torch.testing.assert_close(step, free_step)
