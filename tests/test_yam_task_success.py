"""GPU-free tests that HangMugOnTree success reflects the final state.

    .venv/bin/python -m unittest discover -s tests -v
"""

import types
import unittest
from unittest import mock

import torch

from simscale.envs.tasks import hang_mug_on_tree_manager as mug_task

HOLD_STEPS = 3
TABLE_Z, MUG_INIT_Z = 0.75, 0.80
HANDOVER_Z, HANG_Z = 0.90, 0.95


def body(xyz):
    return types.SimpleNamespace(data=types.SimpleNamespace(
        root_pos_w=types.SimpleNamespace(torch=torch.tensor([xyz], dtype=torch.float32))))


def grasping(left, right):
    return lambda target_object=None: (torch.tensor([left]), torch.tensor([right]))


def mug_env():
    """The state HangMugOnTreeManager.update_stage_success reads, for one environment, no assist."""
    false = torch.zeros(1, dtype=torch.bool)
    zero = torch.zeros(1, dtype=torch.int32)
    return types.SimpleNamespace(
        num_envs=1, device="cpu", grasp_assists={}, robot=types.SimpleNamespace(is_grasping=grasping(False, False)),
        scene={"mug": body([0.5, 0.0, MUG_INIT_Z]), "mug_tree": body([0.5, 0.0, 0.85])},
        mug_init_z=MUG_INIT_Z, mug_height=0.10, _table_z=TABLE_Z, hang_xy_tolerance=0.10,
        _pick_lift_threshold_m=0.05, _handover_lift_threshold_m=0.05, _hang_min_height_m=0.05,
        _hang_stability_threshold=0.03, check_gripper_release_for_hang=True,
        _pick_required_consecutive_steps=HOLD_STEPS, _handover_required_consecutive_steps=HOLD_STEPS,
        _hang_required_consecutive_steps=HOLD_STEPS,
        stage1_success=false.clone(), stage2_success=false.clone(), stage3_success=false.clone(),
        _prev_stage1_success=false.clone(), _prev_stage2_success=false.clone(), _prev_stage3_success=false.clone(),
        _consecutive_pick_steps=zero.clone(), _consecutive_handover_steps=zero.clone(),
        _consecutive_hang_steps=zero.clone(), _stage3_anchor_mug_pos=torch.zeros(1, 3),
        _right_grasp_seen_for_handover=false.clone(), _left_assist_released_for_handover=false.clone(),
        is_recording=lambda: False,
    )


# (left grasp, right grasp, mug xyz) per phase. The real check_hang_success judges the hang.
PICKED = (True, False, [0.3, 0.0, HANDOVER_Z])
HANDED_OVER = (False, True, [0.4, 0.0, HANDOVER_Z])
HANGING = (False, False, [0.52, 0.0, HANG_Z])
ON_TABLE = (False, False, [0.6, 0.2, MUG_INIT_Z])


def run_mug_steps(env, phases):
    """Step the stage logic through (phase, steps) pairs; return task success after each step."""
    history = []
    for (left, right, xyz), steps in phases:
        env.robot.is_grasping = grasping(left, right)
        env.scene["mug"] = body(xyz)
        for _ in range(steps):
            mug_task.HangMugOnTreeManager.update_stage_success(env)
            history.append(bool(mug_task.HangMugOnTreeManager.get_task_success(env)[0]))
    return history


class MugTaskSuccess(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(
            mug_task, "check_pick_success", side_effect=lambda env, *a, **k: env.robot.is_grasping()[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_success_after_hang_hold(self):
        history = run_mug_steps(mug_env(), [(PICKED, HOLD_STEPS), (HANDED_OVER, HOLD_STEPS), (HANGING, HOLD_STEPS)])
        self.assertEqual(history, [False] * (3 * HOLD_STEPS - 1) + [True])

    def test_mug_knocked_off_tree_after_hang_is_failure(self):
        history = run_mug_steps(
            mug_env(), [(PICKED, HOLD_STEPS), (HANDED_OVER, HOLD_STEPS), (HANGING, 10), (ON_TABLE, 1)])
        self.assertTrue(any(history))
        self.assertFalse(history[-1])

    def test_mug_sliding_down_the_tree_is_failure(self):
        sagged = (False, False, [0.52, 0.0, HANG_Z - 0.04])  # still above the hang height, 4 cm below the anchor
        history = run_mug_steps(
            mug_env(), [(PICKED, HOLD_STEPS), (HANDED_OVER, HOLD_STEPS), (HANGING, 10), (sagged, 1)])
        self.assertTrue(history[-2])
        self.assertFalse(history[-1])

    def test_pick_and_handover_stay_earned_after_the_mug_moves_on(self):
        env = mug_env()
        run_mug_steps(env, [(PICKED, HOLD_STEPS), (HANDED_OVER, HOLD_STEPS), (ON_TABLE, 5)])
        self.assertTrue(bool(env.stage1_success[0]))
        self.assertTrue(bool(env.stage2_success[0]))


if __name__ == "__main__":
    unittest.main()
