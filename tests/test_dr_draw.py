"""GPU-free tests of per-episode domain randomization: config, physics draws, their record, visual looks.

    .venv/bin/python -m unittest discover -s tests -v
"""

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
import warp as wp
from isaaclab.assets import BaseRigidObject
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler
from pxr import Usd, UsdLux

from simscale.configs import loader
from simscale.domain_randomization import DomainRandomizationManager, build_domain_randomization_cfg
from simscale.domain_randomization.draw import (
    HDF5_KEY, append_lerobot_row, from_recorded, read_lerobot_rows, truncate_lerobot_rows,
)
from simscale.envs.tasks.yam_bimanual_env_cfg import _arm_drive_gains_are_zero
from simscale.utils.physics_events import randomize_rigid_body_friction, read_physics_draw
from simscale.utils.replay import episode_dr_draw

REPO = Path(__file__).resolve().parents[1]
TASK = "PutPotOnCooktop-Mimic-v0"
OPENARM = {"robot": {"name": "openarm"}}


class FakeView:
    """The PhysX tensor views the events use: per-env, per-shape materials and per-body masses."""

    def __init__(self, num_envs, num_shapes, mass=1.5, links=None):
        self.materials = torch.tensor([0.5, 0.5, 0.1]).repeat(num_envs, num_shapes, 1)
        self.masses = torch.full((num_envs, 1), mass)
        if links:
            self.shared_metatype = types.SimpleNamespace(link_names=list(links))
            self.link_paths = [[f"/env_0/{name}" for name in links]]

    def get_material_properties(self):
        return wp.from_torch(self.materials.clone())

    def set_material_properties(self, materials, env_ids):
        ids = wp.to_torch(env_ids).long()
        self.materials[ids] = wp.to_torch(materials)[ids]

    def get_masses(self):
        return wp.from_torch(self.masses.clone())


class FakeRigidObject(BaseRigidObject):
    """A backend rigid object: a BaseRigidObject, as isaaclab_physx's is, not the factory class."""

    root_view = property(lambda self: self._view)


FakeRigidObject.__abstractmethods__ = frozenset()


def rigid_object(view):
    asset = object.__new__(FakeRigidObject)
    asset._view = view
    return asset


def robot_articulation(view, shapes_per_link):
    sim_view = types.SimpleNamespace(create_rigid_body_view=lambda path: types.SimpleNamespace(
        max_shapes=shapes_per_link[path.rsplit("/", 1)[1]]))
    return types.SimpleNamespace(root_view=view, _physics_sim_view=sim_view)


def fake_env(num_envs=3):
    """Pot (2 shapes), cooktop (3 shapes) and a robot whose two arms each have two finger links."""
    links = {"base": 1, "l_lf": 2, "l_rf": 2, "r_lf": 2, "r_rf": 2}
    scene = {
        "pot": rigid_object(FakeView(num_envs, 2, mass=1.5)),
        "cooktop": rigid_object(FakeView(num_envs, 3, mass=5.0)),
        "robot": robot_articulation(FakeView(num_envs, sum(links.values()), links=links), links),
    }
    arm = lambda name, side: types.SimpleNamespace(name=name, articulation="robot", fingers=[
        types.SimpleNamespace(body=f"{side}_lf"), types.SimpleNamespace(body=f"{side}_rf")])
    spec = types.SimpleNamespace(manipulators=[arm("left_arm", "l"), arm("right_arm", "r")])
    return types.SimpleNamespace(scene=scene, num_envs=num_envs, device="cpu",
                                 cfg=types.SimpleNamespace(_robot_spec=spec))


SECTION = {"enabled": True,
           "objects": {"pot": {"mass_scale": [0.8, 1.2], "friction": [0.4, 0.6]}},
           "fingers": {"friction": [0.4, 0.6]}}


def draw_physics(env, env_ids):
    """The friction events physics randomization adds for SECTION, run as one reset."""
    # A range that excludes FakeView's 0.5, so a skipped write shows.
    randomize_rigid_body_friction(env, env_ids, types.SimpleNamespace(name="pot"), (0.6, 1.2))
    for arm in env.cfg._robot_spec.manipulators:
        randomize_rigid_body_friction(env, env_ids, types.SimpleNamespace(name="robot"), (0.4, 0.6),
                                      body_names=[f.body for f in arm.fingers])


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


class PhysicsDraw(unittest.TestCase):
    def test_one_friction_per_env_on_every_shape_and_restitution_kept(self):
        env = fake_env()
        torch.manual_seed(0)
        draw_physics(env, None)
        pot = env.scene["pot"].root_view.materials
        self.assertTrue(torch.equal(pot[:, :, 0], pot[:, :1, 0].expand_as(pot[:, :, 0])))  # same on all shapes
        self.assertTrue(torch.equal(pot[:, :, 0], pot[:, :, 1]))  # static == dynamic
        self.assertEqual(len(set(pot[:, 0, 0].tolist())), env.num_envs)  # a draw per env
        self.assertTrue(((pot[..., 0] >= 0.6) & (pot[..., 0] <= 1.2)).all())
        self.assertTrue(torch.all(pot[..., 2] == 0.1))
        robot = env.scene["robot"].root_view.materials
        self.assertTrue(torch.all(robot[:, 0, 0] == 0.5))  # base link untouched
        self.assertTrue(((robot[:, 1:, 0] >= 0.4) & (robot[:, 1:, 0] <= 0.6)).all())
        self.assertTrue(torch.equal(robot[:, 1:5, 0], robot[:, 1:2, 0].expand(-1, 4)))  # one per arm
        self.assertFalse(torch.equal(robot[:, 1, 0], robot[:, 5, 0]))  # arms drawn separately

    def test_partial_reset_redraws_only_its_envs(self):
        env = fake_env()
        draw_physics(env, None)
        before = env.scene["pot"].root_view.materials.clone()
        draw_physics(env, torch.tensor([1]))
        after = env.scene["pot"].root_view.materials
        self.assertTrue(torch.equal(before[[0, 2]], after[[0, 2]]))
        self.assertFalse(torch.equal(before[1], after[1]))

    def test_recorded_draw_is_what_physx_holds(self):
        env = fake_env()
        draw_physics(env, None)
        draw = read_physics_draw(env, SECTION, [0, 2])
        pot = env.scene["pot"].root_view
        self.assertEqual(set(draw), {"pot", "left_arm", "right_arm"})
        self.assertTrue(torch.equal(draw["pot"]["mass"], pot.masses[[0, 2]]))
        self.assertTrue(torch.equal(draw["pot"]["friction"], pot.materials[[0, 2], 0, :2]))
        self.assertTrue(torch.equal(draw["right_arm"]["finger_friction"],
                                    env.scene["robot"].root_view.materials[[0, 2], 5, :2]))

    def test_hdf5_episode_round_trip(self):
        env = fake_env()
        draw_physics(env, None)
        recorded = read_physics_draw(env, SECTION, [1])
        episode = EpisodeData()
        for entity, entry in recorded.items():
            for name, value in entry.items():
                episode.add(f"{HDF5_KEY}/physics/{entity}/{name}", value[0])
        episode.add("actions", torch.zeros(4))
        episode.pre_export()
        with tempfile.TemporaryDirectory() as tmp:
            handler = HDF5DatasetFileHandler()
            handler.create(f"{tmp}/gen.hdf5")
            handler.write_episode(episode)
            handler.close()
            handler.open(f"{tmp}/gen.hdf5")
            loaded = handler.load_episode("demo_0", "cpu")
            self.assertEqual(tuple(loaded.data[HDF5_KEY]["physics"]["pot"]["friction"].shape), (1, 2))
            draw = from_recorded(loaded.data[HDF5_KEY])
            handler.close()
        self.assertEqual(draw["physics"]["pot"]["mass"], [1.5])
        self.assertAlmostEqual(draw["physics"]["pot"]["friction"][0],
                               float(env.scene["pot"].root_view.materials[1, 0, 0]), places=6)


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


def light_env(num_envs=2):
    stage = Usd.Stage.CreateInMemory()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1000.0)
    return types.SimpleNamespace(sim=types.SimpleNamespace(stage=stage), num_envs=num_envs, device="cpu",
                                 cfg=types.SimpleNamespace(_robot_spec=types.SimpleNamespace(articulations={})))


def lighting_manager(overrides=None):
    dr_yaml = loader.resolve(TASK, "replay", {**OPENARM, **(overrides or {})})["domain_randomization"]
    cfg = build_domain_randomization_cfg(dr_yaml, enabled=True, material_randomization=False)
    env = light_env()
    manager = DomainRandomizationManager(cfg)
    manager.initialize(env)
    return manager, env


def intensity(env):
    return UsdLux.DomeLight(env.sim.stage.GetPrimAtPath("/World/Light")).GetIntensityAttr().Get()


class VisualDraw(unittest.TestCase):
    def test_reset_records_the_applied_look(self):
        manager, env = lighting_manager()
        manager.apply_randomization(torch.arange(2))
        draw = manager.last_draw
        self.assertEqual(set(draw), {0, 1})
        self.assertEqual(draw[0]["lighting"]["intensity"], [intensity(env)])
        self.assertTrue(300.0 <= intensity(env) <= 1200.0)
        json.dumps(draw)

    def test_one_look_per_episode_by_default(self):
        manager, env = lighting_manager()
        manager.apply_randomization(torch.arange(2))
        look = (intensity(env), json.dumps(manager.last_draw))
        for _ in range(100):
            manager.maybe_apply_randomization_on_step()
        self.assertEqual((intensity(env), json.dumps(manager.last_draw)), look)

    def test_a_positive_interval_redraws_within_the_episode(self):
        manager, env = lighting_manager({"domain_randomization": {"randomize_interval_steps": 30}})
        manager.apply_randomization(torch.arange(2))
        first = intensity(env)
        for _ in range(30):
            manager.maybe_apply_randomization_on_step()
        self.assertNotEqual(intensity(env), first)


class ExportedDraw(unittest.TestCase):
    def test_export_row_joins_source_physics_and_export_visuals(self):
        episode = types.SimpleNamespace(data={HDF5_KEY: {"physics": {"pot": {"mass": torch.tensor([[1.6]])}}}})
        manager = types.SimpleNamespace(is_enabled=True, last_draw={1: {"lighting": {"intensity": [700.0]}}})
        draw = episode_dr_draw(types.SimpleNamespace(_domain_rand_manager=manager), episode, 1)
        self.assertAlmostEqual(draw["physics"]["pot"]["mass"][0], 1.6, places=6)
        self.assertEqual(draw["visual"], {"lighting": {"intensity": [700.0]}})

    def test_nothing_randomized_means_no_row(self):
        disabled = types.SimpleNamespace(is_enabled=False, last_draw={})
        episode = types.SimpleNamespace(data={"actions": torch.zeros(3, 2)})
        self.assertEqual(episode_dr_draw(types.SimpleNamespace(_domain_rand_manager=disabled), episode, 0), {})

    def test_lerobot_rows_and_resume_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(3):
                append_lerobot_row(Path(tmp), index, {"visual": {"lighting": {"intensity": [float(index)]}}})
            truncate_lerobot_rows(Path(tmp), 2)
            rows = read_lerobot_rows(Path(tmp))
        self.assertEqual(sorted(rows), [0, 1])
        self.assertEqual(rows[1]["visual"]["lighting"]["intensity"], [1.0])


class EvaluateRenderer(unittest.TestCase):
    def test_camera_renderer_reaches_the_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            for category in ("Pot", "Cooktop"):
                instance = Path(tmp) / "objects" / category / "item_000000"
                instance.mkdir(parents=True)
                (instance / "asset_size.json").write_text("{}")
                (instance / "a.usd").write_text("")
            command = [sys.executable, str(REPO / "scripts/eval/evaluate.py"), "--task", "PutPotOnCooktop-v0",
                       "--policy", "pkg.mod:make", "--assets-root", f"{tmp}/objects",
                       "--output-root", f"{tmp}/out", "--dry-run"]
            with_renderer = subprocess.run(command + ["--camera-renderer", "isaac_rtx"],
                                           capture_output=True, text=True, check=True, cwd=REPO).stdout
            without = subprocess.run(command, capture_output=True, text=True, check=True, cwd=REPO).stdout
        self.assertIn("--camera_renderer isaac_rtx", with_renderer)
        self.assertNotIn("--camera_renderer", without)


if __name__ == "__main__":
    unittest.main()
