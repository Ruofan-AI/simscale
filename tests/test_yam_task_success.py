"""GPU-free tests that HangMugOnTree and PutChargerInDrawer success reflects the final state.

    .venv/bin/python -m unittest discover -s tests -v
"""

import types
import unittest
from unittest import mock

import torch

from simscale.envs.tasks import hang_mug_on_tree_manager as mug_task
from simscale.envs.tasks import put_charger_in_drawer_manager as charger_task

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


WINDOW = 4
CHARGER_INIT_Z, DRAWER_Z, CABINET_Z, CABINET_HALF_H = 0.77, 0.85, 0.95, 0.20


def charger_env():
    """The state PutChargerInDrawerManager reads to judge success, for one environment, no assist."""
    false = torch.zeros(1, dtype=torch.bool)
    zero = torch.zeros(1, dtype=torch.int32)
    cabinet = body([0.6, 0.0, CABINET_Z])
    cabinet.data.joint_pos = types.SimpleNamespace(torch=torch.zeros(1, 2))
    cls = charger_task.PutChargerInDrawerManager
    env = types.SimpleNamespace(
        num_envs=1, robot=types.SimpleNamespace(is_grasping=grasping(False, False)),
        scene={"charger": body([0.4, 0.0, CHARGER_INIT_Z]), "cabinet": cabinet},
        charger_init_z=CHARGER_INIT_Z, charger_pick_height_m=0.05, _cabinet_half_height=CABINET_HALF_H,
        _drawer_joint_ids=torch.tensor([0, 1]), drawer_open_threshold_m=0.05, drawer_closed_threshold_m=0.03,
        placement_margin_m=0.005, placement_stability_tol_m=0.02,
        _placement_window_frames=WINDOW, _charger_z_history=torch.zeros(1, WINDOW), _charger_z_history_idx=0,
        _frames_since_reset=zero.clone(),
        _pick_required=HOLD_STEPS, _open_required=HOLD_STEPS, _place_required=HOLD_STEPS,
        stage1_success=false.clone(), stage2_success=false.clone(), stage3_success=false.clone(),
        _prev_stage1_success=false.clone(), _prev_stage2_success=false.clone(), _prev_stage3_success=false.clone(),
        _consecutive_pick_steps=zero.clone(), _consecutive_open_steps=zero.clone(),
        _consecutive_place_steps=zero.clone(),
    )
    env._update_charger_z_history = types.MethodType(cls._update_charger_z_history, env)
    env._charger_placed_in_drawer = types.MethodType(cls._charger_placed_in_drawer, env)
    return env


# (left grasp, charger z, drawer opening m) per phase.
LIFTED = (True, CHARGER_INIT_Z + 0.15, 0.0)
OPENED = (True, CHARGER_INIT_Z + 0.15, 0.20)
IN_OPEN_DRAWER = (False, DRAWER_Z, 0.20)
IN_CLOSED_DRAWER = (False, DRAWER_Z, 0.0)
ON_TABLE_DRAWER_CLOSED = (False, CHARGER_INIT_Z, 0.0)


def run_charger_steps(env, phases):
    """Step the stage logic through (phase, steps) pairs; return task success after each step."""
    history = []
    for (left, z, opening), steps in phases:
        env.robot.is_grasping = grasping(left, False)
        env.scene["charger"] = body([0.6, 0.0, z])
        env.scene["cabinet"].data.joint_pos.torch[0, 1] = opening
        for _ in range(steps):
            charger_task.PutChargerInDrawerManager.update_stage_success(env)
            history.append(bool(charger_task.PutChargerInDrawerManager.get_task_success(env)[0]))
    return history


class ChargerTaskSuccess(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(
            charger_task, "check_pick_success", side_effect=lambda env, *a, **k: env.robot.is_grasping()[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_success_with_charger_in_closed_drawer(self):
        history = run_charger_steps(
            charger_env(), [(LIFTED, HOLD_STEPS), (OPENED, HOLD_STEPS), (IN_OPEN_DRAWER, 10),
                            (IN_CLOSED_DRAWER, 1)])
        self.assertFalse(any(history[:-1]))
        self.assertTrue(history[-1])

    def test_charger_knocked_out_before_close_is_failure(self):
        env = charger_env()
        run_charger_steps(env, [(LIFTED, HOLD_STEPS), (OPENED, HOLD_STEPS), (IN_OPEN_DRAWER, 10)])
        self.assertTrue(bool(env.stage3_success[0]))
        history = run_charger_steps(env, [(ON_TABLE_DRAWER_CLOSED, 10)])
        self.assertFalse(any(history))

    def test_pick_and_open_stay_earned_after_drawer_closes(self):
        env = charger_env()
        run_charger_steps(env, [(LIFTED, HOLD_STEPS), (OPENED, HOLD_STEPS), (ON_TABLE_DRAWER_CLOSED, 5)])
        self.assertTrue(bool(env.stage1_success[0]))
        self.assertTrue(bool(env.stage2_success[0]))


if __name__ == "__main__":
    unittest.main()
