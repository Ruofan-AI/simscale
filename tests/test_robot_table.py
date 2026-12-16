"""GPU-free tests for the manipulator table, action layout, drive check and robot registry.

    .venv/bin/python -m unittest discover -s tests -v
"""

import unittest

import numpy as np
import torch

from simscale.configs import get_task_config, resolve_device, robot_overrides
from simscale.robot.manipulator import resolve_indices
from simscale.robot.spec import get_robot, robot_from_config


class IndexByName(unittest.TestCase):
    def test_yam_per_arm_articulation(self):
        spec = get_robot("yam")
        joints = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "left_finger", "right_finger"]
        bodies = ["base", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6", "left_finger", "right_finger"]
        for name in ("left_arm", "right_arm"):
            indices = resolve_indices(spec.manipulator(name), joints, bodies)
            self.assertEqual(indices.arm_joint_ids, (0, 1, 2, 3, 4, 5))
            self.assertEqual((indices.gripper_joint_id, indices.mirror_joint_ids), (6, (7,)))
            self.assertEqual(indices.eef_body_id, 6)

    def test_missing_name_fails(self):
        manipulator = get_robot("yam").manipulator("left_arm")
        with self.assertRaisesRegex(ValueError, "joint6"):
            resolve_indices(manipulator, ["joint1", "joint2", "joint3", "joint4", "joint5", "left_finger",
                                          "right_finger"], ["link_6", "left_finger", "right_finger"])


class ActionLayoutRoundTrip(unittest.TestCase):
    def test_yam_14_matches_old_columns(self):
        layout = get_robot("yam").action_layout
        self.assertEqual(layout.dim, 14)
        self.assertEqual((layout.arm_slice("left_arm"), layout.gripper_index("left_arm")), (slice(0, 6), 6))
        self.assertEqual((layout.arm_slice("right_arm"), layout.gripper_index("right_arm")), (slice(7, 13), 13))

    def test_split_join_and_names(self):
        layout = get_robot("yam").action_layout
        self.assertEqual(layout.segments(), [("left_arm", 0, 6), ("left_gripper", 6, 7),
                                             ("right_arm", 7, 13), ("right_gripper", 13, 14)])
        self.assertEqual(layout.column_names()[6], "left_finger.pos")
        for action in (torch.randn(5, 14), np.random.default_rng(0).normal(size=(5, 14))):
            parts = layout.split(action)
            self.assertEqual(tuple(parts["left_arm"][0].shape), (5, 6))
            self.assertTrue((layout.join(parts, like=action) == action).all())

    def test_join_rejects_missing_part(self):
        layout = get_robot("yam").action_layout
        with self.assertRaises(ValueError):
            layout.join({"left_arm": (torch.zeros(1, 6), torch.zeros(1))}, like=torch.zeros(1))


class GripperSign(unittest.TestCase):
    def test_yam_convention(self):
        yam = get_robot("yam").manipulator("left_arm").gripper
        self.assertEqual((yam.open, yam.closed, yam.closing_sign), (-0.0475, 0.0, 1.0))
        self.assertAlmostEqual(yam.closure(yam.open), 0.0)
        self.assertAlmostEqual(yam.closure(yam.closed), 1.0)
        self.assertAlmostEqual(yam.position(0.5), -0.02375)
        self.assertTrue(yam.is_closer(yam.position(0.5), yam.open))



class RegistrySelection(unittest.TestCase):
    def test_default_is_yam(self):
        spec = robot_from_config(get_task_config("PutPotOnCooktop-v0", "teleoperation"))
        self.assertEqual((spec.name, spec.action_layout.dim), ("yam", 14))

    def test_robot_owns_device(self):
        self.assertEqual(resolve_device("PutPotOnCooktop-v0", "evaluation", None), "cuda")
        self.assertEqual(resolve_device("PutPotOnCooktop-v0", "evaluation", "cuda:0", robot_overrides("yam")),
                         "cuda:0")

    def test_unknown_robot_fails(self):
        with self.assertRaisesRegex(ValueError, "Unknown robot 'aloha'"):
            robot_from_config(get_task_config(None, None, robot_overrides("aloha")))



class EndpointStreamTest(unittest.TestCase):
    def test_command_after_extra_reset_write_starts_at_next_physics_step(self):
        from simscale.robot.openarm.response import Response
        from simscale.robot.openarm.stream import EndpointStream

        home = np.array([0, 0, 0, np.pi / 2, 0, 0, 0])
        stream = EndpointStream(Response.from_assets("left"), home)
        stream.reset(home)
        stream.advance(home, home, np.zeros(7))  # env.reset writes the actuators once more
        stream.align()
        stream.advance(home + 0.01, home, np.zeros(7))
        np.testing.assert_allclose(stream.velocity, 0.01 / 0.025)


if __name__ == "__main__":
    unittest.main()
