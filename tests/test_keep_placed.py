"""GPU-free test of scripts/mimic/keep_placed.py: its output passes check_pot_placement.py.

    .venv/bin/python -m unittest discover -s tests -v
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py

from test_check_pot_placement import BOUNDS, CHECKER, ON_TABLE, PLACED, STEP_DT, write_episode

KEEP = Path(__file__).resolve().parents[1] / "scripts/mimic/keep_placed.py"


def write_file(path, episodes):
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = 1
        data = f.create_group("data")
        data.attrs["ASSETS_INSTANCE_PATHS"] = json.dumps({"pot": "pot", "cooktop": "cooktop"})
        data.attrs["env_args"] = json.dumps({"step_dt": STEP_DT})
        for name, pot_xyz, success in episodes:
            write_episode(data, name, pot_xyz, success)
            data[name].attrs["num_samples"] = 40


class KeepPlaced(unittest.TestCase):
    def test_keeps_only_placed_successes_and_the_file_attrs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for role, (lo, hi) in BOUNDS.items():
                (tmp / "objects" / role).mkdir(parents=True)
                (tmp / "objects" / role / "asset_size.json").write_text(json.dumps({"min": lo, "max": hi}))
            a, b, out = tmp / "a.hdf5", tmp / "b.hdf5", tmp / "kept.hdf5"
            # demo_1 of a is the task-success the geometry refutes; demo_0 of b failed outright.
            write_file(a, [("demo_0", PLACED, True), ("demo_1", ON_TABLE, True)])
            write_file(b, [("demo_0", ON_TABLE, False), ("demo_1", PLACED, True)])

            def checker(*paths):
                return subprocess.run([sys.executable, str(CHECKER), *map(str, paths), "--objects_root",
                                       str(tmp / "objects"), "--json", str(tmp / "report.json")],
                                      capture_output=True, text=True).returncode

            self.assertEqual(checker(a, b), 1)
            subprocess.run([sys.executable, str(KEEP), str(out), str(a), str(b),
                            "--placement", str(tmp / "report.json")], check=True, capture_output=True)
            self.assertEqual(checker(out), 0)
            with h5py.File(out) as f:
                self.assertEqual(int(f.attrs["format_version"]), 1)
                self.assertEqual(sorted(f["data"]), ["demo_0", "demo_1"])
                self.assertEqual(json.loads(f["data"].attrs["kept_from"]),
                                 {"demo_0": f"{a}#demo_0", "demo_1": f"{b}#demo_1"})


if __name__ == "__main__":
    unittest.main()
