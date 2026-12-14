"""GPU-free tests of simscale.utils.replay.restore_state_keeping_targets.

    .venv/bin/python -m unittest discover -s tests -v
"""

import types
import unittest

import torch

from simscale.utils.replay import restore_state_keeping_targets


class FakeCommand:
    """Joint targets as Isaac Lab's ActuatorTargetCommand exposes them."""

    def __init__(self, position, velocity):
        self.position = types.SimpleNamespace(torch=position)
        self.velocity = types.SimpleNamespace(torch=velocity)

    def set_position_index(self, *, value, env_ids):
        self.position.torch[env_ids] = value

    def set_velocity_index(self, *, value, env_ids):
        self.velocity.torch[env_ids] = value


class FakeScene:
    """Restores joint states the way InteractiveScene.reset_to does, targets included."""

    device = "cpu"

    def __init__(self, num_envs=2, num_joints=3):
        self.joint_pos = torch.zeros(num_envs, num_joints)
        self.joint_vel = torch.zeros(num_envs, num_joints)
        command = FakeCommand(torch.zeros(num_envs, num_joints), torch.zeros(num_envs, num_joints))
        self.articulations = {"robot": types.SimpleNamespace(actuators=types.SimpleNamespace(target_command=command))}

    @property
    def command(self):
        return self.articulations["robot"].actuators.target_command

    def reset_to(self, state, env_ids, is_relative):
        joints = state["articulation"]["robot"]
        self.joint_pos[env_ids] = joints["joint_position"]
        self.joint_vel[env_ids] = joints["joint_velocity"]
        self.command.position.torch[env_ids] = joints["joint_position"]
        self.command.velocity.torch[env_ids] = joints["joint_velocity"]


class RestoreStateKeepingTargetsTest(unittest.TestCase):
    def test_restores_the_state_and_keeps_the_previous_action_targets(self):
        scene = FakeScene()
        # The previous action closed the jaw (joint 2) to 0.0 while the object holds it at 6 mm.
        scene.command.position.torch[:] = torch.tensor([0.1, -0.2, 0.0])
        scene.command.velocity.torch[:] = 0.0
        position_targets = scene.command.position.torch.clone()
        state = {"articulation": {"robot": {
            "joint_position": torch.tensor([[0.1, -0.2, 0.006]]),
            "joint_velocity": torch.tensor([[0.01, 0.02, 0.03]]),
        }}}

        restore_state_keeping_targets(scene, state, [1])

        torch.testing.assert_close(scene.joint_pos[1], torch.tensor([0.1, -0.2, 0.006]))
        torch.testing.assert_close(scene.joint_vel[1], torch.tensor([0.01, 0.02, 0.03]))
        torch.testing.assert_close(scene.command.position.torch, position_targets)
        torch.testing.assert_close(scene.command.velocity.torch, torch.zeros(2, 3))
        # The jaw still reads as held open 6 mm short of its command.
        self.assertAlmostEqual(float(scene.joint_pos[1, 2] - scene.command.position.torch[1, 2]), 0.006, places=6)


if __name__ == "__main__":
    unittest.main()
