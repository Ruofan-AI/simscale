import unittest

from simscale.robot.manipulator import GripperSpec, Side
from simscale.robot.spec import get_robot


class RobotTableTest(unittest.TestCase):
    def test_yam(self):
        spec = get_robot()
        self.assertEqual([m.side for m in spec.manipulators], [Side.LEFT, Side.RIGHT])
        for side, name in ((Side.LEFT, "left_arm"), (Side.RIGHT, "right_arm")):
            arm = spec.manipulator_for(side)
            self.assertEqual((arm.name, arm.articulation), (name, name))
            self.assertEqual(arm.arm_joints, tuple(f"joint{i}" for i in range(1, 7)))
            self.assertEqual(arm.gripper, GripperSpec("left_finger", ("right_finger",), -0.0475, 0.0))
            self.assertEqual((arm.eef_body, arm.attach_body), ("link_6", "link_6"))
            self.assertEqual([f.path for f in arm.fingers], ["arm/left_finger", "arm/right_finger"])
            self.assertEqual(arm.home_rad, (0.0,) * 6)
            self.assertEqual(spec.articulations[name].usd_path, "simscale/robot/yam/arm/yam.usd")

    def test_calibration_overrides(self):
        points = [[0, 0, 1], [0, 1, 0], [0, -1, 0]]
        model = {"usd_file": "other.usd", "finger_keypoints": {"lf": points}}
        spec = get_robot(overrides={
            "gripper": {"models": {"other": model}, "right_finger_open_pos": 0.04, "attach_link": "arm/link_5"},
            "arms": {"left": {"quaternion": [0, 1, 0, 0], "controller": {"joint1": {"damping": 7}}}},
        }).with_gripper_model("other")
        self.assertEqual(spec.fingers["lf"]["keypoints"], points)
        self.assertEqual(spec.attach_link_name, "link_5")
        self.assertEqual(spec.manipulator_for(Side.RIGHT).attach_body, "link_5")
        self.assertEqual(spec.manipulator_for(Side.RIGHT).gripper.open_m, 0.04)
        self.assertEqual(spec.articulations["left_arm"].quaternion_wxyz, (0, 1, 0, 0))
        self.assertEqual(spec.arm_quaternion("left"), (1, 0, 0, 0))
        self.assertEqual(spec.controller_gains("left")["joint1"]["damping"], 7)

    def test_arm_overrides(self):
        right = {"fingers": ["rf", "lf"], "attach_body": "wrist"}
        spec = get_robot(overrides={"gripper": {"attach_link": "arm/tool"}, "manipulators": {"right_arm": right}})
        self.assertEqual([m.attach_body for m in spec.manipulators], ["tool", "wrist"])
        self.assertEqual(spec.contact_sensor_topology()["right_arm"][0][1], "RightArm/arm/right_finger")
        self.assertEqual(set(spec.fingers), {"lf", "rf"})
        with self.assertRaisesRegex(KeyError, "unknown"):
            spec.arm_prim_root("unknown")
