"""GPU-free tests that a Mimic config supplied by a Gym caller gets its task's resolved settings.

    .venv/bin/python -m unittest discover -s tests -v
"""

import unittest
from unittest import mock

import simscale.envs.mimic.hang_mug_on_tree_mimic_env as mug
import simscale.envs.mimic.put_pot_on_cooktop_mimic_env as pot
from simscale.envs.mimic.hang_mug_on_tree_mimic_env_cfg import HangMugOnTreeMimicEnvCfg
from simscale.envs.mimic.put_pot_on_cooktop_mimic_env_cfg import PutPotOnCooktopMimicEnvCfg
from simscale.robot.spec import get_robot


def _env_cfg(module, env_class_name, make, cfg_class, **kwargs):
    """Call a registered Mimic factory with a supplied config and return the config its env receives.

    A caller supplies a config that it built and made the robot's, since the robot sets the timing.
    """
    cfg = cfg_class()
    cfg.configure_robot(get_robot("yam"))
    with mock.patch.object(module, env_class_name, lambda cfg, **_: cfg):
        return make(cfg=cfg, **kwargs)


class PrebuiltMimicConfigTest(unittest.TestCase):
    def test_pot_config_gets_its_subtasks_and_constraints(self):
        cfg = _env_cfg(pot, "PutPotOnCooktopMimicEnv", pot.make_put_pot_on_cooktop_mimic_env,
                       PutPotOnCooktopMimicEnvCfg)
        self.assertTrue(cfg.subtask_configs["left_arm"])
        self.assertTrue(cfg.subtask_configs["right_arm"])
        self.assertTrue(cfg.task_constraint_configs)

    def test_mug_config_aligns_the_tree_approach_offset_with_its_window(self):
        cfg = _env_cfg(mug, "HangMugOnTreeMimicEnv", mug.make_hang_mug_on_tree_mimic_env,
                       HangMugOnTreeMimicEnvCfg,
                       config_overrides={"mimic_signals": {"left_tree_motion_started_window_s": 0.4}})
        offsets = [s.source_start_signal_offset_steps for s in cfg.subtask_configs["left_arm"]
                   if getattr(s, "source_start_signal", None) == "left_tree_motion_started"]
        target_after_onset_steps_at_30_hz, window_steps_at_30_hz = 45, 12
        self.assertEqual(offsets, [target_after_onset_steps_at_30_hz - window_steps_at_30_hz])


if __name__ == "__main__":
    unittest.main()
