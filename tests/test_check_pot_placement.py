"""GPU-free tests of scripts/openarm/check_pot_placement.py on small synthetic HDF5 files.

    .venv/bin/python -m unittest discover -s tests -v
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

CHECKER = Path(__file__).resolve().parents[1] / "scripts/openarm/check_pot_placement.py"
STEP_DT = 0.025
COOKTOP = [0.7, -0.3, 0.7776, 0.0, 0.0, 0.0, 1.0]
ON_TOP_Z = 0.7776 + 0.0259 + 0.1023  # cooktop top face + the pot's bottom offset
BOUNDS = {"pot": ([-0.15, -0.11, -0.1023], [0.15, 0.11, 0.1023]),
          "cooktop": ([-0.16, -0.16, -0.0259], [0.16, 0.16, 0.0259])}


def write_episode(data, name, pot_xyz, success=None, last_velocity=0.0, steps=40):
    ep = data.create_group(name)
    ep["actions"] = np.zeros((steps, 16))
    pose = np.tile([*pot_xyz, 0.0, 0.0, 0.0, 1.0], (steps, 1))
    velocity = np.zeros((steps, 6))
    velocity[-1, 0] = last_velocity
    ep["states/rigid_object/pot/root_pose"] = pose
    ep["states/rigid_object/pot/root_velocity"] = velocity
    ep["states/rigid_object/cooktop/root_pose"] = np.tile(COOKTOP, (steps, 1))
    if success is not None:
        ep.attrs["success"] = success


def check(episodes):
    """Run the checker on one file of ``(name, pot_xyz, success, last_velocity)``; return (exit, report)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for role, (lo, hi) in BOUNDS.items():
            (tmp / "objects" / role).mkdir(parents=True)
            (tmp / "objects" / role / "asset_size.json").write_text(json.dumps({"min": lo, "max": hi}))
        path = tmp / "demos.hdf5"
        with h5py.File(path, "w") as f:
            data = f.create_group("data")
            data.attrs["ASSETS_INSTANCE_PATHS"] = json.dumps({"pot": "pot", "cooktop": "cooktop"})
            data.attrs["env_args"] = json.dumps({"step_dt": STEP_DT})
            for name, pot_xyz, success, last_velocity in episodes:
                write_episode(data, name, pot_xyz, success, last_velocity)
        done = subprocess.run([sys.executable, str(CHECKER), str(path), "--objects_root", str(tmp / "objects"),
                               "--json", str(tmp / "report.json")], capture_output=True, text=True)
        return done.returncode, json.loads((tmp / "report.json").read_text())[str(path)]


PLACED = (0.7, -0.3, ON_TOP_Z)
ON_TABLE = (0.7, 0.15, 0.85)


class CheckPotPlacement(unittest.TestCase):
    def test_recorded_success_that_the_geometry_refutes_is_a_disagreement(self):
        code, report = check([("demo_0", PLACED, True, 0.0), ("demo_1", ON_TABLE, True, 0.0),
                              ("demo_2", ON_TABLE, False, 0.0)])
        self.assertEqual(report["disagreements"], ["demo_1"])
        self.assertEqual(code, 1)

    def test_agreeing_labels_pass(self):
        code, report = check([("demo_0", PLACED, True, 0.0), ("demo_1", ON_TABLE, False, 0.0)])
        self.assertEqual((code, report["disagreements"]), (0, []))

    def test_episodes_without_a_success_label_fail_loudly(self):
        code, report = check([("demo_0", PLACED, None, 0.0), ("demo_1", ON_TABLE, True, 0.0)])
        self.assertEqual(report["unlabeled"], ["demo_0"])
        self.assertEqual(code, 2)

    def test_one_chattering_velocity_sample_on_a_resting_pot_is_still(self):
        # Gate new_limited demo_2: the pose holds still while the last velocity sample reads 0.107 m/s.
        code, report = check([("demo_0", PLACED, True, 0.107)])
        self.assertTrue(report["episodes"]["demo_0"]["on_cooktop"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
