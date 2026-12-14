"""GPU-free tests that a task's success reflects the final state, not an earlier moment.

    .venv/bin/python -m unittest discover -s tests -v
"""

import asyncio
import math
import types
import unittest
from unittest import mock

import torch

import simscale.utils.mimic_patches as mimic_patches
from simscale.envs.tasks import put_pot_on_cooktop_manager as pot_task

HOLD_STEPS = 3


def pot_env():
    """The state PutPotOnCooktopManager.update_stage_success reads, for one environment."""
    false = torch.zeros(1, dtype=torch.bool)
    zero = torch.zeros(1, dtype=torch.int32)
    return types.SimpleNamespace(
        num_envs=1, robot=None, pot_init_z=0.0, pot_height=0.2, cooktop_height=0.05,
        pick_by_two_hands=True, check_gripper_release_for_ontop=True, gripper_release_mode="both",
        _pick_lift_threshold_m=0.05, _ontop_height_tolerance_m=0.02, cooktop_face_xy=((-0.16, -0.16), (0.16, 0.16)),
        _ontop_orientation_tolerance_rad=0.2,
        _pick_required_consecutive_steps=HOLD_STEPS, _ontop_required_consecutive_steps=HOLD_STEPS,
        stage1_success=false.clone(), stage2_success=false.clone(),
        _prev_stage1_success=false.clone(), _prev_stage2_success=false.clone(),
        _consecutive_pick_steps=zero.clone(), _consecutive_ontop_steps=zero.clone(),
        is_recording=lambda: False,
    )


def run_pot_steps(env, phases):
    """Step the stage logic through (picked, on_cooktop, steps) phases; return success after each step."""
    history = []
    for picked, on_cooktop, steps in phases:
        with mock.patch.object(pot_task, "check_pick_success", return_value=torch.tensor([picked])), \
                mock.patch.object(pot_task, "check_ontop_success", return_value=torch.tensor([on_cooktop])):
            for _ in range(steps):
                pot_task.PutPotOnCooktopManager.update_stage_success(env)
                history.append(bool(pot_task.PutPotOnCooktopManager.get_task_success(env)[0]))
    return history


class PotTaskSuccess(unittest.TestCase):
    def test_success_after_place_hold(self):
        env = pot_env()
        history = run_pot_steps(env, [(True, False, HOLD_STEPS), (False, True, HOLD_STEPS)])
        self.assertEqual(history[-1], True)
        self.assertEqual(history[:-1], [False] * (2 * HOLD_STEPS - 1))

    def test_pot_knocked_off_after_place_is_failure(self):
        env = pot_env()
        history = run_pot_steps(env, [(True, False, HOLD_STEPS), (False, True, 10), (False, False, 1)])
        self.assertTrue(any(history))
        self.assertFalse(history[-1])

    def test_pick_stays_earned_after_release(self):
        env = pot_env()
        run_pot_steps(env, [(True, False, HOLD_STEPS), (False, False, 5)])
        self.assertTrue(bool(env.stage1_success[0]))


# cooking_pot_000000 on induction_cooktop_000000: heights and the cooktop's top-face bounds.
POT_H, COOKTOP_H = 0.2045, 0.0518
FACE_XY = ((-0.1623, -0.1639), (0.1623, 0.1639))
COOKTOP_QUAT = (0.0, 0.0, -0.7071067811865476, 0.7071067811865476)  # the scene's cooktop yaw, xyzw


def resting_pot_scene(local_xy, tilt_rad):
    """Pot resting at ``local_xy`` in the cooktop frame, tilted about x, at the stacked height."""
    from isaaclab.utils.math import quat_apply

    def body(pos, quat):
        data = types.SimpleNamespace(root_pos_w=types.SimpleNamespace(torch=torch.tensor([pos])),
                                     root_quat_w=types.SimpleNamespace(torch=torch.tensor([quat])))
        return types.SimpleNamespace(data=data)

    cooktop = torch.tensor([0.7, -0.3, 0.7776])
    offset = quat_apply(torch.tensor([COOKTOP_QUAT]), torch.tensor([[*local_xy, 0.0]]))[0]
    pot = cooktop + offset + torch.tensor([0.0, 0.0, COOKTOP_H / 2 + POT_H / 2])
    tilt = (math.sin(tilt_rad / 2), 0.0, 0.0, math.cos(tilt_rad / 2))
    return types.SimpleNamespace(scene={"pot": body(pot.tolist(), tilt), "cooktop": body(cooktop.tolist(), COOKTOP_QUAT)})


def on_cooktop(local_xy, tilt_rad, face_xy=FACE_XY):
    from isaaclab.managers import SceneEntityCfg
    from simscale.utils.task_logic import check_ontop_success

    return bool(check_ontop_success(
        resting_pot_scene(local_xy, tilt_rad), SceneEntityCfg("pot"), SceneEntityCfg("cooktop"),
        pot_height=POT_H, cooktop_height=COOKTOP_H, cooktop_face_xy=face_xy,
        height_tolerance=0.02, orientation_tolerance=0.2,
    )[0])


class PotRestsOverTheCooktopFace(unittest.TestCase):
    def test_pot_centred_over_the_face_is_on_the_cooktop(self):
        # Gate s2_base demo_23's final pose (cooktop frame).
        self.assertTrue(on_cooktop((-0.119, -0.105), 0.007))

    def test_pot_hanging_past_the_face_edge_is_not_on_the_cooktop(self):
        # Gate s2_arm_scale demo_11: 0.184 m from the cooktop centre, inside the old 0.23 m radius,
        # but 1.7 cm past the face's y edge and leaning 0.137 rad.
        self.assertFalse(on_cooktop((-0.031, -0.181), 0.137))

    def test_face_bounds_are_in_the_cooktop_frame(self):
        # A long, narrow face, yawed -90 degrees in the world: long along the cooktop's own x.
        narrow = ((-0.3, -0.1), (0.3, 0.1))
        self.assertTrue(on_cooktop((0.25, 0.0), 0.0, narrow))
        self.assertFalse(on_cooktop((0.0, 0.15), 0.0, narrow))


class TeleopSaveRecordsTheVerdict(unittest.TestCase):
    """A saved teleop episode carries the task's success at save time as its HDF5 label."""

    def save(self, success):
        from simscale.teleoperation.teleop_server import TeleopManagerWrapper

        labels, exported = {}, []

        def export():
            exported.append(dict(labels))
            return True

        recorder = types.SimpleNamespace(
            set_success_to_episodes=lambda env_ids, values: labels.update(zip(env_ids, values)))
        task_env = types.SimpleNamespace(num_envs=1, recorder_manager=recorder, save_trajectory=export,
                                         get_task_success=lambda: torch.tensor([success]))
        wrapper = types.SimpleNamespace(task_env=task_env, current_demo_count=0, total_demos_collected=0,
                                        demos_per_asset=1)
        self.assertTrue(TeleopManagerWrapper.save_trajectory(wrapper))
        return exported[0]  # the labels the exported episode carried

    def test_kept_failure_is_labelled_failed(self):
        self.assertEqual(self.save(False), {0: False})

    def test_success_is_labelled_successful(self):
        self.assertEqual(self.save(True), {0: True})


class MimicTrialJudgedAtEnd(unittest.TestCase):
    """A generated trial whose success term fired mid-trial but fails at the end exports as failed."""

    def setUp(self):
        from isaaclab_mimic.datagen.data_generator import DataGenerator

        self.DataGenerator = DataGenerator
        self.saved = (DataGenerator.generate, mimic_patches._PATCHED_FINAL_STATE_SUCCESS)
        self.export_demo_seen = []

        async def upstream_generate(gen, env_id, success_term, *args, export_demo=True, **kwargs):
            # Upstream ORs the success term over every executed step.
            self.export_demo_seen.append(export_demo)
            return {"success": True, "initial_state": {}}

        DataGenerator.generate = upstream_generate
        mimic_patches._PATCHED_FINAL_STATE_SUCCESS = False
        mimic_patches.judge_trials_by_final_state()

    def tearDown(self):
        self.DataGenerator.generate, mimic_patches._PATCHED_FINAL_STATE_SUCCESS = self.saved

    def run_trial(self, final_success):
        recorder = mock.Mock()
        gen = types.SimpleNamespace(env=types.SimpleNamespace(device="cpu", recorder_manager=recorder))
        term = types.SimpleNamespace(func=lambda env: torch.tensor([final_success]), params={})
        results = asyncio.run(self.DataGenerator.generate(gen, env_id=0, success_term=term))
        (env_ids, flags), _ = recorder.set_success_to_episodes.call_args
        recorder.export_episodes.assert_called_once()
        return results["success"], bool(flags.flatten()[0])

    def test_failed_final_state_rejects_trial(self):
        self.assertEqual(self.run_trial(False), (False, False))
        self.assertEqual(self.export_demo_seen, [False])

    def test_successful_final_state_accepts_trial(self):
        self.assertEqual(self.run_trial(True), (True, True))


if __name__ == "__main__":
    unittest.main()
