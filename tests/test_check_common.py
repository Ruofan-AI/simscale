import argparse
import fcntl
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from scripts.checks import check_common


class ComparisonTest(unittest.TestCase):
    def test_equal_inputs_give_no_difference(self):
        arrays = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.int64(4)}
        self.assertEqual(check_common.compare_arrays("file", arrays, {k: v.copy() for k, v in arrays.items()}), [])

    def test_each_array_difference_is_reported(self):
        values = np.arange(6, dtype=np.float32).reshape(2, 3)
        one_ulp, negative_zero = values.copy(), values.copy()
        one_ulp[0, 1] = np.nextafter(values[0, 1], np.float32(2))
        negative_zero[0, 0] = -0.0
        for name, other in (("missing", None), ("ulp", one_ulp), ("sign", negative_zero),
                            ("dtype", values.astype(np.float64)), ("shape", values.reshape(3, 2))):
            with self.subTest(name=name):
                changed = {} if other is None else {"joint_targets": other}
                found = check_common.compare_arrays("file", {"a": values, "joint_targets": values}, {"a": values, **changed})
                self.assertEqual(len(found), 1, found)
                self.assertIn("joint_targets", found[0].message)

    def test_nested_hdf5_dataset_change_fails_the_compare(self):
        with tempfile.TemporaryDirectory() as root:
            for run, value in (("first", 1.0), ("second", 2.0)):
                path = Path(root, run, "out.hdf5")
                self.assertTrue(path.parent.resolve().is_relative_to(Path(root).resolve()))
                path.parent.mkdir()
                self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                with h5py.File(path, "w") as file:
                    file["data/demo_0/actions"] = np.array([[value, 0.0], [value, value]])
                    file["data/demo_1/actions"] = np.array([value])
                    file["data/demo_2/actions"] = np.zeros(int(value))
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(check_common.compare_dirs(["out.hdf5"], Path(root, "first"), Path(root, "second")), 1)
            self.assertIn("4 values differ, key/shape/dtype mismatches: 1\n", output.getvalue())
            self.assertIn("data/demo_0/actions[0, 0]", output.getvalue())
            self.assertIn("data/demo_2/actions", output.getvalue())

    def test_each_mode_requires_finite_replay_outputs(self):
        parser = argparse.ArgumentParser()
        check_common.add_check_args(parser)
        with tempfile.TemporaryDirectory() as root:
            folder, golden = Path(root), Path(root, "golden")
            self.enterContext(patch.object(check_common, "GOLDEN_DIR", golden))
            for name, key in (("out.hdf5", "data/demo_0/states/rigid_object/pot/root_pose"),
                              ("targets.npz", "joint_targets_0")):
                path = folder / name
                for value in (1.0, np.nan, np.inf, -np.inf):
                    self.assertTrue(path.resolve().is_relative_to(folder.resolve()))
                    if path.suffix == ".hdf5":
                        with h5py.File(path, "w") as file:
                            file[key] = np.array([[0.0, value]], dtype=np.float32)
                    else:
                        np.savez(path, joint_targets_0=np.array([[[0.0]], [[value]]], dtype=np.float32))
                    for flags in (["--write-golden"], ["--output-dir", root], []):
                        args = parser.parse_args(flags)
                        self.assertTrue(golden.resolve().is_relative_to(folder.resolve()))
                        with self.subTest(name=name, value=value, flags=flags), check_common.golden_files(args.write_golden):
                            error = self.assertRaisesRegex(check_common.CheckFailed, key)
                            with nullcontext() if value == 1.0 else error:
                                self.assertEqual(check_common.finish_outputs([name], folder, args), 0)
                            self.assertEqual(check_common.read_arrays(golden / name)[key].flat[-1], 1.0)

    def test_failed_update_preserves_both_originals(self):
        names = ("out.hdf5", "targets.npz")
        replace = Path.replace
        with tempfile.TemporaryDirectory() as root:
            golden = Path(root, "golden")
            self.enterContext(patch.object(check_common, "GOLDEN_DIR", golden))

            def write(name, contents):
                self.assertTrue(Path(root, name).resolve().is_relative_to(Path(root).resolve()))
                Path(root, name).write_bytes(contents)

            def update(files=names):
                self.assertTrue(golden.resolve().is_relative_to(Path(root).resolve()))
                with check_common.golden_files(write=True):
                    check_common.write_golden(files, Path(root))

            def fail_second(source, target):
                if target.exists() and target.read_bytes() == b"obsolete":
                    raise PermissionError(target)
                if target == golden / names[1]:
                    fd = os.open(golden, os.O_RDONLY)
                    self.addCleanup(os.close, fd)
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    raise PermissionError(target)
                return replace(source, target)

            for name in names:
                write(name, b"old")
            with patch.object(Path, "replace", fail_second), self.assertRaises(PermissionError):
                update()
            self.assertEqual(list(golden.iterdir()), [])
            update()
            write(names[0], b"new")
            for fault, files, error in ((nullcontext(), (names[0], "missing"), FileNotFoundError),
                                        (patch("os.access", return_value=False), names, PermissionError),
                                        (patch.object(Path, "replace", fail_second), names, PermissionError)):
                with fault, self.assertRaises(error):
                    update(files)
                self.assertEqual([(golden / n).read_bytes() for n in names], [b"old", b"old"])
                self.assertEqual(set(golden.iterdir()), {golden / n for n in names})
            write(names[1], b"new")
            update()
            self.assertEqual([(golden / n).read_bytes() for n in names], [b"new", b"new"])

            write(names[0], b"obsolete")
            with patch.object(Path, "replace", fail_second), self.assertRaises(check_common.CheckFailed) as error:
                update()
            backup, = golden.glob("*/out.hdf5.old")
            self.assertIn(str(backup.parent), str(error.exception))
            self.assertEqual(backup.read_bytes(), b"new")
            with self.assertRaises(check_common.CheckFailed), check_common.golden_files(write=False):
                self.fail("Read a partially restored recording")


class LayerUnitsTest(unittest.TestCase):
    def test_importing_helpers_keeps_usd_and_torch_unloaded(self):
        probe = "import sys\nfrom scripts.checks import check_common\nsys.exit('pxr' in sys.modules or 'torch' in sys.modules)"
        subprocess.run([sys.executable, "-c", probe], check=True)

    def test_invalid_meters_per_unit_is_rejected(self):
        for scale in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                check_common.LayerUnits(scale, check_common.UpAxis.Z)

    def test_up_axis_x_is_rejected(self):
        with self.assertRaises(ValueError):
            check_common.UpAxis("X")


class ReplayProgramTest(unittest.TestCase):
    def read(self, expected_width: int = 14, **changes: np.ndarray | None):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        arrays = {"actions": np.zeros((3, 5, 14)), "lengths": np.array([5, 4, 1]),
                  "pot_pose": poses, "cooktop_pose": poses} | changes
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "program.npz")
            self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
            np.savez(path, **{key: value for key, value in arrays.items() if value is not None})
            return check_common.read_replay_program(path, expected_width)

    def test_valid_program_is_read(self):
        np.testing.assert_array_equal(self.read().lengths, [5, 4, 1])
        self.assertEqual(self.read(7, actions=np.zeros((3, 5, 7))).actions.shape, (3, 5, 7))

    def test_poses_require_rigid_transforms(self):
        for name in ("pot_pose", "cooktop_pose"):
            for row, column, value in ((0, 0, 0), (1, 1, -1), (0, 1, 0.1), (3, 0, 1), (3, 3, 0),
                                       (2, 3, np.finfo(np.float64).max)):
                poses = np.repeat(np.eye(4)[None], 3, axis=0)
                poses[2, row, column] = value
                with self.subTest(name=name, row=row, column=column), self.assertRaisesRegex(ValueError, name):
                    self.read(**{name: poses})

    def test_replay_requires_three_sequences(self):
        for count in (0, 2, 4):
            poses = np.repeat(np.eye(4)[None], count, axis=0)
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.read(actions=np.zeros((count, 5, 14)), lengths=np.ones(count, dtype=int),
                          pot_pose=poses, cooktop_pose=poses)

    def test_recording_requires_matching_metadata(self):
        expected = {"pot": str(check_common.REPO_ROOT / "objects/Pot_eval/model")}
        assets = '{"pot":"Pot_eval/model"}'
        task = '{"env_name":"task","type":2}'
        invalid = check_common.CheckFailed
        cases = [(1, task, assets, None), (1, task, None, KeyError), (1, task, "invalid", ValueError),
                 (1, task, "{}", invalid), (1, task, '{"pot":"Pot_eval/other"}', invalid)]
        cases.extend((version, task, assets, invalid) for version in (None, 0, 2, 1.0))
        cases.extend((1, args, assets, invalid) for args in (None, "invalid", "[]", "{}", '{"env_name":"other"}'))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "replay.hdf5")
            for version, args, paths, error in cases:
                self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                with h5py.File(path, "w") as file:
                    data = file.create_group("data")
                    for group, key, value in ((file, "format_version", version), (data, "env_args", args),
                                              (data, "ASSETS_INSTANCE_PATHS", paths)):
                        if value is not None:
                            group.attrs[key] = value
                with self.subTest(case=(version, args, paths)), self.assertRaises(error) if error else nullcontext():
                    check_common.assert_recording_metadata(path, expected, "task")

    def test_recording_requires_integer_sample_counts(self):
        program = self.read()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "replay.hdf5")
            for key, expected in (("total", 10), ("num_samples", 4)):
                for value in (None, 0, expected + 1, float(expected), [expected]):
                    self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                    with h5py.File(path, "w") as file:
                        data = file.create_group("data")
                        data.attrs["total"] = 10
                        for i, steps in enumerate((5, 4, 1)):
                            demo = data.create_group(f"demo_{i}")
                            demo.attrs["num_samples"] = steps
                            for field in ("actions", "processed_actions"):
                                demo[field] = np.zeros((steps, 14))
                        group = data if key == "total" else data["demo_1"]
                        del group.attrs[key]
                        if value is not None:
                            group.attrs[key] = value
                    with self.subTest(key=key, value=value), self.assertRaisesRegex(check_common.CheckFailed, key):
                        check_common.assert_recording(path, program, {})

    def test_recording_requires_all_steps_of_each_sequence(self):
        path = check_common.REPO_ROOT / "simscale/evaluation/programs/data/pot_000000.npz"
        program = check_common.read_replay_program(path, 14)
        golden = check_common.GOLDEN_DIR / "yam_replay.hdf5"
        required = {"initial_state/articulation/left_arm/joint_velocity": 8, "states/rigid_object/pot/root_pose": 7,
                    "obs/right_gripper_state": 1}
        with check_common.golden_files(write=False):
            check_common.assert_recording(golden, program, required)
            arrays = check_common.read_arrays(golden)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "replay.hdf5")
            faults = [(f"data/demo_0/{key}", axis) for key in (*required, "actions", "processed_actions")
                      for axis in (None, 0, 1)]
            for key, axis in faults + [("data/demo_2", None), ("data/demo_3", None)]:
                self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                with h5py.File(path, "w") as file:
                    for name, values in arrays.items():
                        if not name.startswith(key):
                            file[name] = values
                        elif axis is not None:
                            file[name] = np.delete(values, -1, axis=axis)
                    if key == "data/demo_3":
                        file.copy("data/demo_0", key)
                    file["data"].attrs["total"] = 1219
                    for i, steps in enumerate((437, 411, 371)):
                        if f"data/demo_{i}" in file:
                            file[f"data/demo_{i}"].attrs["num_samples"] = steps
                with self.subTest(key=key, axis=axis), self.assertRaises(check_common.CheckFailed):
                    check_common.assert_recording(path, program, required)

    def test_bad_values_are_rejected(self):
        with self.assertRaises(ValueError):
            self.read(0, actions=np.zeros((3, 5, 0)))
        for name, value in [("actions", None), ("actions", np.zeros((3, 5, 7))), ("lengths", np.array([5, 4])),
                            ("actions", np.full((3, 5, 14), np.nan)), ("actions", np.zeros((3, 5, 14), complex)),
                            ("pot_pose", np.full((3, 4, 4), np.inf)), ("cooktop_pose", np.full((3, 4, 4), np.nan)),
                            ("pot_pose", np.zeros((3, 4, 3))), ("cooktop_pose", np.zeros((2, 4, 4))),
                            ("lengths", np.array([5, 4, 1.5])),
                            ("lengths", np.array([5, 4, 1], dtype="timedelta64[s]")),
                            ("lengths", np.array([5, 4, 0])), ("lengths", np.array([6, 4, 1]))]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.read(**{name: value})


class BaselineCommandsTest(unittest.TestCase):
    def test_replay_rejects_abbreviated_repeat_before_launch(self):
        result = subprocess.run([sys.executable, "scripts/checks/check_yam_replay.py", "--rep", "--device", "cuda:0"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments: --rep", result.stderr)

    def test_runner_selection(self):
        with tempfile.TemporaryDirectory() as root:
            runner = Path(root, "scripts/checks/run_yam_baseline.py")

            def write(path, text):
                self.assertTrue(path.parent.resolve().is_relative_to(Path(root).resolve()))
                path.parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                path.write_text(text)

            def run(*args):
                return subprocess.run([sys.executable, runner, *args], text=True, capture_output=True)

            def launches(*args):
                result = run(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                return [line for line in result.stdout.splitlines() if not line.startswith("[BASELINE]")]

            write(runner, Path("scripts/checks/run_yam_baseline.py").read_text())
            self.assertEqual(run().returncode, 2)
            checks = "replay lerobot demos mimic sysid viewports teleop policy overlays benchmark".split()
            replay, view = "check_yam_replay.py", "check_yam_viewports.py"
            for name in checks:
                write(runner.with_name(f"check_yam_{name}.py"), f"import sys\nprint('{name}', *sys.argv[1:])\n")
            for args in (("--on", replay), ("--rep",), ("--only", f"{replay},missing.py"),
                         ("--only", "missing.py", "--only", replay)):
                bad = run(*args)
                self.assertEqual((bad.returncode, bad.stdout), (2, ""), args)
                self.assertIn("missing.py" if args[0] == "--only" else args[0], bad.stderr)
            expected = [name if name == "viewports" else f"{name} --headless" for name in checks]
            self.assertEqual(launches(), expected)
            write(Path(root, "tests/test_no_fixed_robot_names.py"),
                  "import unittest\nclass Discovery(unittest.TestCase):\n    def test_run(self):\n        print('T11')\n")
            self.assertEqual(launches(), expected + ["T11"])
            self.assertEqual(launches("--only", replay), ["replay --headless"])
            for args in (("--only", replay, "--only", view), ("--only", f"{replay},{view}")):
                self.assertEqual(launches(*args, "--repeat"), ["replay --headless --repeat", "viewports --repeat"])


if __name__ == "__main__":
    unittest.main()
