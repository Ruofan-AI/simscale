"""GPU-free tests that replay warms the scene up exactly when the recording session did.

    .venv/bin/python -m unittest discover -s tests -v
"""

import types
import unittest

import torch

from simscale.utils.replay import WARM_UP_STEPS, recorded_warm_up_steps, warm_up_physics


class ReplayRepeatsTheRecordedWarmUp(unittest.TestCase):
    def test_noted_warm_up_is_repeated(self):
        self.assertEqual(recorded_warm_up_steps({"robot": "yam", "warm_up_steps": 12}), 12)
        self.assertEqual(recorded_warm_up_steps({"robot": "openarm", "warm_up_steps": 0}), 0)

    def test_published_yam_recording_is_not_warmed_up(self):
        # The published datasets' env_args, as downloaded.
        self.assertEqual(recorded_warm_up_steps({"env_name": "", "type": 2}), 0)
        self.assertEqual(recorded_warm_up_steps({"robot": "yam", "step_dt": 1 / 30}), 0)

    def test_unnoted_openarm_recording_is_warmed_up(self):
        env_args = {"env_name": "PutPotOnCooktop-v0", "robot": "openarm", "step_dt": 0.025, "physics_dt": 0.001}
        self.assertEqual(recorded_warm_up_steps(env_args), WARM_UP_STEPS)


class FakeEnv:
    """Records resets and steps; holds an HDF5 handler whose env_args merge like Isaac Lab's."""

    def __init__(self, recording):
        self.calls, self.env_args = [], {"robot": "openarm"}
        handler = types.SimpleNamespace(_hdf5_file_stream=object() if recording else None,
                                        add_env_args=self.env_args.update)
        self.recorder_manager = types.SimpleNamespace(_dataset_file_handler=handler)
        self.robot = types.SimpleNamespace(measured_action=lambda: torch.zeros(1, 14))

    def reset(self, warm_up=True, seed=None):
        self.calls.append(("reset", seed))

    def step(self, action):
        self.calls.append(("step", None))


class WarmUpIsReproducible(unittest.TestCase):
    def test_first_reset_takes_the_seed(self):
        env = FakeEnv(recording=False)
        warm_up_physics(env, steps=2, seed=7)
        self.assertEqual(env.calls, [("reset", 7), ("step", None), ("step", None), ("reset", None)])

    def test_open_recording_notes_the_warm_up_for_replay(self):
        env = FakeEnv(recording=True)
        warm_up_physics(env, steps=3)
        self.assertEqual(recorded_warm_up_steps(env.env_args), 3)

    def test_no_open_recording_is_left_untouched(self):
        env = FakeEnv(recording=False)
        warm_up_physics(env, steps=3)
        self.assertEqual(env.env_args, {"robot": "openarm"})


if __name__ == "__main__":
    unittest.main()
