"""GPU-free tests of physics randomization config.

    .venv/bin/python -m unittest discover -s tests -v
"""

import types
import unittest

from simscale.configs import loader
from simscale.envs.tasks.yam_bimanual_env_cfg import _arm_drive_gains_are_zero

TASK = "PutPotOnCooktop-Mimic-v0"
OPENARM = {"robot": {"name": "openarm"}}


class PhysicsRandomizationConfig(unittest.TestCase):
    def test_off_in_every_mode_unless_enabled(self):
        for mode in loader.VALID_MODES:
            self.assertFalse(loader.resolve(TASK, mode, OPENARM)["physics_randomization"]["enabled"], mode)

    def test_enabling_keeps_task_ranges_and_the_openarm_finger_range(self):
        section = loader.resolve(TASK, "mimicgen", {**OPENARM, "physics_randomization": {"enabled": True}})[
            "physics_randomization"]
        self.assertTrue(section["enabled"])
        self.assertEqual(section["objects"]["pot"]["mass_scale"], [0.8, 1.2])
        self.assertEqual(section["fingers"]["friction"], [0.4, 0.6])

    def test_finger_range_belongs_to_openarm(self):
        self.assertNotIn("fingers", loader.resolve(TASK, "mimicgen", {"robot": {"name": "yam"}})["physics_randomization"])

    def test_rejects_invalid_sections(self):
        for bad in ({"objects": {"pot": {"mass_scale": [1.2, 0.8]}}},
                    {"objects": {"pot": {"mass_scale": [0.0, 1.2]}}},
                    {"objects": {"pot": {"friction": [-0.1, 0.5]}}},
                    {"objects": {"pot": {"mass": [1.0, 2.0]}}},
                    {"objects": {"kettle": {"friction": [0.5, 1.0]}}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                loader.resolve(TASK, "mimicgen", {**OPENARM, "physics_randomization": bad})


class ControllerGains(unittest.TestCase):
    def test_zero_gain_arm_actuators_cannot_take_gain_randomization(self):
        joints = [f"openarm_left_joint{i}" for i in range(1, 8)]
        explicit = types.SimpleNamespace(actuators={
            "left": types.SimpleNamespace(joint_names_expr=["openarm_left_joint[1-7]"], stiffness=0.0, damping=0.0),
            "grippers": types.SimpleNamespace(joint_names_expr=["openarm_.*finger.*"], stiffness=1500.0, damping=40.0)})
        implicit = types.SimpleNamespace(actuators={
            "arm": types.SimpleNamespace(joint_names_expr=["openarm_left_joint.*"], stiffness={".*": 80.0}, damping=4.0)})
        self.assertTrue(_arm_drive_gains_are_zero(explicit, joints))
        self.assertFalse(_arm_drive_gains_are_zero(implicit, joints))


if __name__ == "__main__":
    unittest.main()
