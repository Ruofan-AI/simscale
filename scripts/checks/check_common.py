import argparse
import enum
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import InitVar, dataclass, fields
from pathlib import Path

import h5py
import numpy as np

from simscale.datasets.metadata import read_asset_paths

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = Path(__file__).resolve().parent / "data" / "golden"
GOLDEN_CODE_COMMIT = "2daf695"


class CheckFailed(Exception):
    pass


class UpAxis(enum.Enum):
    Y = "Y"
    Z = "Z"


@dataclass(frozen=True)
class LayerUnits:
    meters_per_unit: float
    up_axis: UpAxis

    def __post_init__(self) -> None:
        if not np.isfinite(self.meters_per_unit) or self.meters_per_unit <= 0:
            raise ValueError(f"meters_per_unit must be finite and positive, found {self.meters_per_unit}")


GATE_BARS = ("gate_horizontal_bar.usd", "gate_vertical_bar.usd")
GATE_BAR_UNITS = LayerUnits(0.01, UpAxis.Y)
DEFAULT_LAYER_UNITS = LayerUnits(1.0, UpAxis.Z)


@dataclass(frozen=True)
class ReplayProgram:
    actions: np.ndarray
    lengths: np.ndarray
    pot_pose: np.ndarray
    cooktop_pose: np.ndarray
    expected_width: InitVar[int]

    def __post_init__(self, expected_width: int) -> None:
        if expected_width <= 0:
            raise ValueError(f"expected_width must be positive, found {expected_width}")
        if self.actions.ndim != 3 or self.actions.shape[0] != 3 or self.actions.shape[2] != expected_width:
            raise ValueError(f"actions has shape {self.actions.shape}, expected (3, steps, {expected_width})")
        sequences, steps, _ = self.actions.shape
        pose_shape = (sequences, 4, 4)
        for name, shape in (("lengths", (sequences,)), ("pot_pose", pose_shape), ("cooktop_pose", pose_shape)):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        for name in ("actions", "pot_pose", "cooktop_pose"):
            values = getattr(self, name)
            if values.dtype.kind not in "fiu":
                raise ValueError(f"{name} must be real, found {values.dtype}")
            finite = np.isfinite(values)
            if not finite.all():
                raise ValueError(f"{name} contains a nonfinite value: {values[~finite][0]}")
        if self.lengths.dtype.kind not in ("i", "u"):
            raise ValueError(f"lengths must have an integer dtype, found {self.lengths.dtype}")
        bad = [int(length) for length in self.lengths if not 1 <= length <= steps]
        if bad:
            raise ValueError(f"lengths {bad} are not from 1 to {steps}")


def read_replay_program(path: Path, expected_width: int) -> ReplayProgram:
    keys = [field.name for field in fields(ReplayProgram)]
    with np.load(path) as data:
        missing = sorted(set(keys) - set(data.files))
        if missing:
            raise ValueError(f"{path} lacks the keys {missing}")
        return ReplayProgram(expected_width=expected_width, **{key: data[key] for key in keys})


def assert_recording_assets(path: Path, expected: dict[str, str]) -> None:
    found = read_asset_paths(path, REPO_ROOT / "objects")
    if found != expected:
        raise CheckFailed(f"{path}: expected assets {expected}, found {found}")


def assert_recording(path: Path, program: ReplayProgram, widths: dict[str, int]) -> None:
    expected = {f"demo_{i}" for i in range(len(program.lengths))}
    required = widths | dict.fromkeys(("actions", "processed_actions"), program.actions.shape[2])
    with h5py.File(path, "r") as file:
        found = set(file.get("data", ()))
        if found != expected:
            raise CheckFailed(f"{path}: expected {sorted(expected)}, found {sorted(found)}")
        for index, steps in enumerate(program.lengths):
            demo = file[f"data/demo_{index}"]
            for key, width in required.items():
                rows = 1 if key.startswith("initial_state/") else steps
                item = demo.get(key)
                shape = item.shape if isinstance(item, h5py.Dataset) else None
                if shape != (rows, width):
                    raise CheckFailed(f"{demo.name}/{key}: expected {(rows, width)}, found {shape}")


def add_check_args(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--repeat", action="store_true", help="Run the check twice and compare the runs.")
    mode.add_argument("--write-golden", action="store_true", help="Write the golden files.")
    mode.add_argument("--output-dir", type=Path, help="Write outputs to a new folder without comparing them.")


def assert_layer_units(stage, usd, usd_geom) -> None:
    layers = [layer for layer in stage.GetUsedLayers() if not layer.anonymous]
    for layer in layers:
        layer_stage = usd.Stage.Open(layer, usd.Stage.LoadNone)
        found = LayerUnits(usd_geom.GetStageMetersPerUnit(layer_stage), UpAxis(usd_geom.GetStageUpAxis(layer_stage)))
        expected = GATE_BAR_UNITS if Path(layer.realPath).name in GATE_BARS else DEFAULT_LAYER_UNITS
        if found != expected:
            raise CheckFailed(f"{layer.identifier}: expected {expected}, found {found}")
    print(f"[CHECK] {len(layers)} layers have the expected units")


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".npz":
        with np.load(path) as data:
            return {key: data[key] for key in data.files}
    with h5py.File(path, "r") as file:
        return {item.name.removeprefix("/"): item[()] for item in datasets(file)}


def datasets(group: h5py.Group):
    for item in group.values():
        if isinstance(item, h5py.Dataset):
            yield item
        else:
            yield from datasets(item)


def compare_arrays(name: str, a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> list[str]:
    found = [f"{name}: key {key} is in only one file" for key in sorted(a.keys() ^ b.keys())]
    for key in sorted(a.keys() & b.keys()):
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != y.shape or x.dtype != y.dtype:
            found.append(f"{name}:{key}: {x.dtype}{x.shape} != {y.dtype}{y.shape}")
        elif x.tobytes() != y.tobytes():
            x_bytes, y_bytes = (np.frombuffer(v.tobytes(), np.uint8).reshape(v.size, -1) for v in (x, y))
            index = np.unravel_index(np.flatnonzero((x_bytes != y_bytes).any(axis=1))[0], x.shape)
            found.append(f"{name}:{key}{[int(i) for i in index]}: {x[index]!r} != {y[index]!r}")
    return found


def compare_dirs(names: Sequence[str], first: Path, second: Path) -> int:
    found = [line for name in names
             for line in compare_arrays(name, read_arrays(first / name), read_arrays(second / name))]
    for line in found:
        print(f"[CHECK] differs {line}")
    print(f"[CHECK] {'FAIL' if found else 'PASS'}: {len(found)} values differ")
    return int(bool(found))


def assert_golden_code() -> None:
    paths = ["simscale", "scripts", ":(exclude)scripts/checks"]
    changed = subprocess.run(["git", "diff", "--name-only", GOLDEN_CODE_COMMIT, "--", *paths],
                             cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", *paths],
                               cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout
    if changed or untracked:
        raise CheckFailed(f"Code differs from {GOLDEN_CODE_COMMIT}:\n{changed}{untracked}")


def finish(args: argparse.Namespace, names: Sequence[str], output_dir: Path) -> int:
    if args.output_dir is not None:
        return 0
    if args.write_golden:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(output_dir / name, GOLDEN_DIR / name)
        print(f"[CHECK] wrote {len(names)} golden files")
        return 0
    return compare_dirs(names, output_dir, GOLDEN_DIR)


def run_twice(names: Sequence[str], argv: list[str]) -> int:
    argv = [arg for arg in argv if arg != "--repeat"]
    with tempfile.TemporaryDirectory() as root:
        runs = [Path(root) / f"run_{index}" for index in range(2)]
        for run in runs:
            code = subprocess.run([sys.executable, *argv, "--output-dir", str(run)]).returncode
            if code:
                print(f"[CHECK] FAIL: run exited {code}")
                return code
        return compare_dirs(names, *runs)
