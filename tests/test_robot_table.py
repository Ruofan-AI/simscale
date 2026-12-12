"""GPU-free tests for the manipulator table, action layout, drive check and robot registry.

    .venv/bin/python -m unittest discover -s tests -v
"""

import types
import unittest

import numpy as np
import torch

from simscale.configs import get_task_config, resolve_device, robot_overrides
from simscale.robot.manipulator import resolve_indices
from simscale.robot.registry import ROBOTS, check_drives
from simscale.robot.spec import get_robot, robot_from_config

# PhysX joint order of the calibrated OpenArm, measured by scripts/openarm/probe_spawn.py
# (Phase 1, Isaac Sim 6.2). Left and right arm joints interleave.
OPENARM_PHYSX_JOINTS = [
    "openarm_left_joint1", "openarm_right_joint1", "openarm_left_joint2", "openarm_right_joint2",
    "openarm_left_joint3", "openarm_right_joint3", "openarm_left_joint4", "openarm_right_joint4",
    "openarm_left_joint5", "openarm_right_joint5", "openarm_left_joint6", "openarm_right_joint6",
    "openarm_left_joint7", "openarm_right_joint7", "openarm_left_finger_joint1",
    "openarm_left_finger_joint2", "openarm_right_finger_joint1", "openarm_right_finger_joint2",
]
# Rigid bodies from the USD (design doc section 2.4), interleaved like the joints.
OPENARM_BODIES = ["openarm_body_link"] + [
    f"openarm_{side}_{link}"
    for link in ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand",
                 "ee_tcp", "left_finger", "right_finger")
    for side in ("left", "right")
]


class IndexByName(unittest.TestCase):
    def test_openarm_interleaved_order(self):
        spec = get_robot("openarm")
        left = resolve_indices(spec.manipulator("left_arm"), OPENARM_PHYSX_JOINTS, OPENARM_BODIES)
        right = resolve_indices(spec.manipulator("right_arm"), OPENARM_PHYSX_JOINTS, OPENARM_BODIES)
        self.assertEqual(left.arm_joint_ids, (0, 2, 4, 6, 8, 10, 12))
        self.assertEqual(right.arm_joint_ids, (1, 3, 5, 7, 9, 11, 13))
        self.assertEqual((left.gripper_joint_id, left.mirror_joint_ids), (14, (15,)))
        self.assertEqual((right.gripper_joint_id, right.mirror_joint_ids), (16, (17,)))
        for name, indices in (("left", left), ("right", right)):
            self.assertEqual(OPENARM_BODIES[indices.eef_body_id], f"openarm_{name}_ee_tcp")
            self.assertEqual(OPENARM_BODIES[indices.attach_body_id], f"openarm_{name}_hand")
            self.assertEqual([OPENARM_BODIES[i] for i in indices.finger_body_ids],
                             [f"openarm_{name}_left_finger", f"openarm_{name}_right_finger"])
        # Reading a joint vector through the indices returns each arm's joints in table order.
        q = torch.arange(len(OPENARM_PHYSX_JOINTS), dtype=torch.float32)[None]
        self.assertEqual([OPENARM_PHYSX_JOINTS[int(i)] for i in q[0, list(left.arm_joint_ids)]],
                         list(spec.manipulator("left_arm").arm_joints))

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
        manipulator = get_robot("openarm").manipulator("left_arm")
        with self.assertRaisesRegex(ValueError, "openarm_left_joint7"):
            resolve_indices(manipulator, [j for j in OPENARM_PHYSX_JOINTS if j != "openarm_left_joint7"],
                            OPENARM_BODIES)


class ActionLayoutRoundTrip(unittest.TestCase):
    def test_openarm_16(self):
        layout = get_robot("openarm").action_layout
        self.assertEqual(layout.dim, 16)
        self.assertEqual(layout.segments(), [("left_arm", 0, 7), ("left_gripper", 7, 8),
                                             ("right_arm", 8, 15), ("right_gripper", 15, 16)])
        self.assertEqual(len(layout.column_names()), 16)
        self.assertEqual(layout.column_names()[7], "left_finger.pos")
        for like in (torch.zeros(1), np.zeros(1)):
            action = (torch.randn(5, 16) if isinstance(like, torch.Tensor)
                      else np.random.default_rng(0).normal(size=(5, 16)))
            parts = layout.split(action)
            self.assertEqual(tuple(parts["left_arm"][0].shape), (5, 7))
            self.assertEqual(tuple(parts["right_arm"][1].shape), (5,))
            rebuilt = layout.join(parts, like=action)
            self.assertTrue((rebuilt == action).all())
        action = torch.arange(16.0)[None]
        self.assertEqual(action[0, layout.gripper_index("right_arm")].item(), 15.0)
        self.assertEqual(action[0, layout.arm_slice("right_arm")].tolist(), [8.0 + i for i in range(7)])

    def test_yam_14_matches_old_columns(self):
        layout = get_robot("yam").action_layout
        self.assertEqual(layout.dim, 14)
        self.assertEqual((layout.arm_slice("left_arm"), layout.gripper_index("left_arm")), (slice(0, 6), 6))
        self.assertEqual((layout.arm_slice("right_arm"), layout.gripper_index("right_arm")), (slice(7, 13), 13))

    def test_join_rejects_missing_part(self):
        layout = get_robot("openarm").action_layout
        with self.assertRaises(ValueError):
            layout.join({"left_arm": (torch.zeros(1, 7), torch.zeros(1))}, like=torch.zeros(1))


class GripperSign(unittest.TestCase):
    def test_openarm_and_yam_conventions(self):
        openarm = get_robot("openarm").manipulator("left_arm").gripper
        yam = get_robot("yam").manipulator("left_arm").gripper
        self.assertEqual((openarm.open, openarm.closed, openarm.closing_sign), (0.0472, 0.0, -1.0))
        self.assertEqual((yam.open, yam.closed, yam.closing_sign), (-0.0475, 0.0, 1.0))
        for gripper in (openarm, yam):
            self.assertAlmostEqual(gripper.closure(gripper.open), 0.0)
            self.assertAlmostEqual(gripper.closure(gripper.closed), 1.0)
            self.assertAlmostEqual(gripper.position(gripper.closure(0.6 * gripper.open)), 0.6 * gripper.open)
            half = gripper.position(0.5)
            self.assertTrue(gripper.is_closer(half, gripper.open))
            self.assertFalse(gripper.is_closer(half, gripper.closed))
        self.assertAlmostEqual(openarm.position(0.5), 0.0236)
        self.assertAlmostEqual(yam.position(0.5), -0.02375)
        positions = torch.tensor([0.0472, 0.0236, 0.0])
        self.assertTrue(torch.allclose(openarm.closure(positions), torch.tensor([0.0, 0.5, 1.0])))


class DriveCheck(unittest.TestCase):
    def setUp(self):
        from simscale.robot.openarm.openarm import calibrated_actuators

        self.spec = get_robot("openarm")
        self.actuators = calibrated_actuators()

    def articulations(self, actuators):
        return {"robot": types.SimpleNamespace(actuators=actuators)}

    def test_calibrated_openarm_passes(self):
        check_drives(self.spec, self.articulations(self.actuators))

    def test_missing_damping_fails(self):
        self.actuators["grippers"].damping = None
        with self.assertRaisesRegex(ValueError, "openarm_left_finger_joint1: actuator grippers has no damping"):
            check_drives(self.spec, self.articulations(self.actuators))

    def test_uncovered_joint_fails(self):
        self.actuators["grippers"].joint_names_expr = ["openarm_(left|right)_finger_joint1"]
        with self.assertRaisesRegex(ValueError, r"openarm_left_finger_joint2: matched by actuators \[\]"):
            check_drives(self.spec, self.articulations(self.actuators))

    def test_dict_gain_without_joint_fails(self):
        self.actuators["grippers"].stiffness = {"openarm_left_finger_joint.*": 1500.0}
        with self.assertRaisesRegex(ValueError, "openarm_right_finger_joint1: actuator grippers has no stiffness"):
            check_drives(self.spec, self.articulations(self.actuators))


class RegistrySelection(unittest.TestCase):
    def test_default_is_yam(self):
        spec = robot_from_config(get_task_config("PutPotOnCooktop-v0", "teleoperation"))
        self.assertEqual((spec.name, spec.action_layout.dim), ("yam", 14))

    def test_robot_flag_selects_openarm(self):
        config = get_task_config("PutPotOnCooktop-v0", "teleoperation", robot_overrides("openarm"))
        spec = robot_from_config(config)
        self.assertEqual((spec.name, spec.action_layout.dim), ("openarm", 16))
        self.assertEqual(list(spec.articulations), ["robot"])
        self.assertEqual((spec.simulation.physics_dt, spec.simulation.decimation), (0.001, 25))
        self.assertAlmostEqual(spec.simulation.control_dt, 0.025)
        self.assertFalse(spec.simulation.use_newton_actuators)
        # The task's own robot overrides still merge over the selected robot.
        self.assertEqual(spec.grasp_detection["check_pad"], False)

    def test_robot_owns_device(self):
        self.assertEqual(resolve_device("PutPotOnCooktop-v0", "evaluation", None, robot_overrides("openarm")), "cpu")
        self.assertEqual(resolve_device("PutPotOnCooktop-v0", "evaluation", None), "cuda")
        self.assertEqual(resolve_device("PutPotOnCooktop-v0", "evaluation", "cuda:0", robot_overrides("openarm")),
                         "cuda:0")

    def test_unknown_robot_fails(self):
        with self.assertRaisesRegex(ValueError, "Unknown robot 'aloha'"):
            robot_from_config(get_task_config(None, None, robot_overrides("aloha")))

    def test_registry_matches_configs(self):
        self.assertEqual(sorted(ROBOTS), ["openarm", "yam"])


class RobotLayers(unittest.TestCase):
    """``robots.<name>`` config blocks apply only when that robot is selected."""

    def test_openarm_uses_its_workstation_and_shifted_pot(self):
        for task, mode in (("PutPotOnCooktop-v0", "teleoperation"), ("PutPotOnCooktop-Mimic-v0", "mimicgen")):
            config = get_task_config(task, mode, robot_overrides("openarm"))
            self.assertEqual(config["workstation"]["asset"], "workstation_openarm.usda")
            self.assertEqual(config["objects"]["pot"]["position_offset"], [-0.10, 0.0, 0.0])
            self.assertNotIn("position_offset", config["objects"]["cooktop"])

    def test_yam_is_unchanged(self):
        config = get_task_config("PutPotOnCooktop-v0", "teleoperation")
        self.assertEqual(config["workstation"]["asset"], "workstation_table_collision.usda")
        self.assertNotIn("position_offset", config["objects"]["pot"])
        self.assertNotIn("robots", config)

    def test_call_site_overrides_win(self):
        overrides = {"robot": {"name": "openarm"}, "workstation": {"asset": "workstation_table_collision.usda"}}
        config = get_task_config("PutPotOnCooktop-v0", "teleoperation", overrides)
        self.assertEqual(config["workstation"]["asset"], "workstation_table_collision.usda")


class OpenArmPads(unittest.TestCase):
    def test_pad_axis_runs_from_fingertip_plane_to_pad_base(self):
        for manipulator in get_robot("openarm").manipulators:
            for finger in manipulator.fingers:
                tip, base1, base2 = (np.array(p) for p in finger.keypoints)
                axis = 0.5 * (base1 + base2) - tip
                # Finger +z points out of the fingers: the pad runs 0.0776 m back from the tip.
                np.testing.assert_allclose(axis, [0.0, 0.0, -0.0776], atol=1e-9)
                self.assertAlmostEqual(np.linalg.norm(axis) / 2, 0.0388)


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
