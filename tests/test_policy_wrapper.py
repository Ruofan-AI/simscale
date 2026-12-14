"""GPU-free tests: the evaluation policy wrapper follows each robot's action layout.

    .venv/bin/python -m unittest discover -s tests -v
"""

import unittest

import torch

from simscale.evaluation.yam_policy_wrapper import YamActionChunkPolicy
from simscale.robot.spec import get_robot


def observations(layout, batch):
    """Policy observations whose state is 0, 1, ..., layout.dim - 1 in action order."""
    policy, column = {}, 0
    for m in layout.manipulators:
        policy[f"{m.name}_joint_pos"] = torch.arange(column, column + m.dof).float().repeat(batch, 1)
        policy[f"{m.side}_gripper_state"] = torch.full((batch, 1), float(column + m.dof))
        column += m.dof + 1
    policy["top_camera_rgb"] = torch.zeros((batch, 4, 4, 3), dtype=torch.uint8)
    return {"policy": policy}


class Recorder:
    """Returns a fixed prediction and keeps the inputs it was given."""

    def __init__(self, output):
        self.output, self.inputs = output, []

    def predict(self, inputs):
        self.inputs.append(inputs)
        return self.output


class LayoutWidths(unittest.TestCase):
    def test_openarm_state_and_named_components(self):
        layout = get_robot("openarm").action_layout
        model = Recorder({
            "left_arm": torch.full((2, 7), 1.0), "left_gripper": torch.full((2, 1), 2.0),
            "right_arm": torch.full((2, 7), 3.0), "right_gripper": torch.full((2, 1), 4.0),
        })
        policy = YamActionChunkPolicy(model, layout=layout, num_envs=2, device="cpu")
        action = policy.act(observations(layout, 2))
        self.assertEqual(tuple(model.inputs[0].state.shape), (2, 16))
        self.assertEqual(model.inputs[0].state[0].tolist(), list(range(16)))
        self.assertEqual(tuple(action.shape), (2, 16))
        self.assertEqual(action[0].tolist(), [1.0] * 7 + [2.0] + [3.0] * 7 + [4.0])

    def test_yam_width_rejected_for_openarm(self):
        layout = get_robot("openarm").action_layout
        model = Recorder({
            "left_arm": torch.zeros((1, 6)), "left_gripper": torch.zeros((1, 1)),
            "right_arm": torch.zeros((1, 6)), "right_gripper": torch.zeros((1, 1)),
        })
        policy = YamActionChunkPolicy(model, layout=layout, num_envs=1, device="cpu")
        with self.assertRaisesRegex(ValueError, r"left_arm must have shape \[1, horizon, 7\]"):
            policy.act(observations(layout, 1))
        flat = YamActionChunkPolicy(Recorder(torch.zeros((1, 14))), layout=layout, num_envs=1, device="cpu")
        with self.assertRaisesRegex(ValueError, r"\[1, horizon, 16\]"):
            flat.act(observations(layout, 1))

    def test_yam_chunks_execute_in_order(self):
        layout = get_robot("yam").action_layout
        chunk = torch.arange(3 * 14).float().reshape(1, 3, 14)
        policy = YamActionChunkPolicy(Recorder(chunk), layout=layout, num_envs=1, device="cpu",
                                      n_action_steps=3)
        obs = observations(layout, 1)
        self.assertEqual([policy.act(obs)[0, 0].item() for _ in range(3)], [0.0, 14.0, 28.0])

    def test_warmup_holds_measured_state(self):
        layout = get_robot("openarm").action_layout
        policy = YamActionChunkPolicy(Recorder(torch.zeros((1, 16))), layout=layout, num_envs=1,
                                      device="cpu", warmup_steps=1)
        self.assertEqual(policy.act(observations(layout, 1))[0].tolist(), [float(i) for i in range(16)])


if __name__ == "__main__":
    unittest.main()
