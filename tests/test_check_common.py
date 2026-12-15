import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from scripts.checks import check_common, run_yam_baseline


class CompareArraysTest(unittest.TestCase):
    def assert_one_difference(self, first: dict, second: dict, key: str) -> None:
        found = check_common.compare_arrays("file", first, second)
        self.assertEqual(len(found), 1, found)
        self.assertIn(key, found[0])

    def test_equal_inputs_give_no_difference(self):
        arrays = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.int64(4)}
        copy = {key: value.copy() for key, value in arrays.items()}
        self.assertEqual(check_common.compare_arrays("file", arrays, copy), [])

    def test_one_ulp_change_is_reported(self):
        value = np.ones(3, dtype=np.float32)
        changed = value.copy()
        changed[1] = np.nextafter(changed[1], np.float32(2))
        self.assert_one_difference({"a": value}, {"a": changed}, "a")

    def test_negative_zero_is_reported(self):
        self.assert_one_difference({"a": np.array([0.0])}, {"a": np.array([-0.0])}, "a")

    def test_missing_key_is_reported(self):
        self.assert_one_difference({"a": np.zeros(1), "b": np.zeros(1)}, {"a": np.zeros(1)}, "b")

    def test_dtype_change_is_reported(self):
        self.assert_one_difference({"a": np.zeros(2, np.float32)}, {"a": np.zeros(2, np.float64)}, "a")

    def test_shape_change_is_reported(self):
        self.assert_one_difference({"a": np.zeros((2, 3))}, {"a": np.zeros((3, 2))}, "a")

    def test_nested_hdf5_dataset_change_fails_the_compare(self):
        with tempfile.TemporaryDirectory() as root:
            for run, value in (("first", 1.0), ("second", 2.0)):
                path = Path(root, run, "out.hdf5")
                self.assertTrue(path.parent.resolve().is_relative_to(Path(root).resolve()))
                path.parent.mkdir()
                self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                with h5py.File(path, "w") as file:
                    file["data/demo_0/actions"] = np.array([value])
            self.assertEqual(check_common.compare_dirs(["out.hdf5"], Path(root, "first"), Path(root, "second")), 1)


class LayerUnitsTest(unittest.TestCase):
    def test_zero_meters_per_unit_is_rejected(self):
        with self.assertRaises(ValueError):
            check_common.LayerUnits(0.0, check_common.UpAxis.Z)

    def test_up_axis_x_is_rejected(self):
        with self.assertRaises(ValueError):
            check_common.UpAxis("X")


class ReplayProgramTest(unittest.TestCase):
    def read(self, expected_width: int = 14, **changes: np.ndarray | None):
        arrays = {"actions": np.zeros((3, 5, 14)), "lengths": np.array([5, 4, 1]),
                  "pot_pose": np.zeros((3, 4, 4)), "cooktop_pose": np.zeros((3, 4, 4))} | changes
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "program.npz")
            self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
            np.savez(path, **{key: value for key, value in arrays.items() if value is not None})
            return check_common.read_replay_program(path, expected_width)

    def test_valid_program_is_read(self):
        np.testing.assert_array_equal(self.read().lengths, [5, 4, 1])
        self.assertEqual(self.read(7, actions=np.zeros((3, 5, 7))).actions.shape, (3, 5, 7))

    def test_bad_values_are_rejected(self):
        with self.assertRaises(ValueError):
            self.read(0, actions=np.zeros((3, 5, 0)))
        for name, value in [("actions", None), ("actions", np.zeros((3, 5, 7))), ("lengths", np.array([5, 4])),
                            ("pot_pose", np.zeros((3, 4, 3))), ("cooktop_pose", np.zeros((2, 4, 4))),
                            ("lengths", np.array([5, 4, 1.5])),
                            ("lengths", np.array([5, 4, 1], dtype="timedelta64[s]")),
                            ("lengths", np.array([5, 4, 0])), ("lengths", np.array([6, 4, 1]))]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.read(**{name: value})


class BaselineCommandsTest(unittest.TestCase):
    def commands(self, only=None, repeat=False, has_t11_test=True) -> dict[str, list[str]]:
        return run_yam_baseline.baseline_commands(run_yam_baseline.CHECKS, only, repeat, has_t11_test)

    def test_each_check_except_viewports_runs_headless(self):
        for name, command in self.commands(has_t11_test=False).items():
            with self.subTest(name=name):
                self.assertEqual("--headless" in command, name != "check_yam_viewports.py")

    def test_repeat_is_passed_only_when_asked(self):
        self.assertIn("--repeat", self.commands(repeat=True)["check_yam_replay.py"])
        self.assertNotIn("--repeat", self.commands()["check_yam_replay.py"])

    def test_t11_test_runs_only_when_it_exists_and_only_is_not_given(self):
        t11 = "test_no_fixed_robot_names.py"
        self.assertIn(t11, self.commands())
        self.assertNotIn(t11, self.commands(has_t11_test=False))
        self.assertEqual(list(self.commands(only=["check_yam_replay.py"])), ["check_yam_replay.py"])

    def test_unknown_only_name_is_rejected(self):
        with self.assertRaises(ValueError):
            self.commands(only=["check_yam_nothing.py"])


if __name__ == "__main__":
    unittest.main()
