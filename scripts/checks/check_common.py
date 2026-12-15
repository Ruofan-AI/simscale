"""Shared steps of the Isaac Sim checks in ``scripts/checks/``."""

import argparse
import importlib.metadata
import shutil
import subprocess
import sys
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = Path(__file__).resolve().parent / "data" / "golden"
GOLDEN_CODE_COMMIT = "2daf695"


class CheckFailed(Exception):
    pass


@dataclass(frozen=True)
class LayerUnits:
    meters_per_unit: float
    up_axis: str

    def __post_init__(self) -> None:
        if self.meters_per_unit <= 0 or self.up_axis not in ("Y", "Z"):
            raise ValueError(f"Invalid layer units {self}")


LAYER_UNITS = {
    "gate_horizontal_bar.usd": LayerUnits(0.01, "Y"),
    "gate_vertical_bar.usd": LayerUnits(0.01, "Y"),
}
DEFAULT_LAYER_UNITS = LayerUnits(1.0, "Z")


def add_check_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repeat", action="store_true", help="Run the check twice and compare the runs.")
    parser.add_argument("--write-golden", action="store_true", help="Write the golden files.")
    parser.add_argument("--output-dir", type=Path, help="Only write the outputs to this folder.")


def print_platform() -> None:
    import torch

    print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
    print(f"[CHECK] GPU {torch.cuda.get_device_name(0)}")


def assert_layer_units(stage) -> None:
    from pxr import Usd, UsdGeom

    layers = [layer for layer in stage.GetUsedLayers() if not layer.anonymous]
    for layer in layers:
        layer_stage = Usd.Stage.Open(layer, Usd.Stage.LoadNone)
        found = LayerUnits(UsdGeom.GetStageMetersPerUnit(layer_stage), UsdGeom.GetStageUpAxis(layer_stage))
        expected = LAYER_UNITS.get(Path(layer.realPath).name, DEFAULT_LAYER_UNITS)
        if found != expected:
            raise CheckFailed(f"{layer.identifier}: expected {expected}, found {found}")
    print(f"[CHECK] {len(layers)} layers have the expected units")


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".npz":
        with np.load(path) as data:
            return {key: data[key] for key in data.files}
    arrays = {}
    with h5py.File(path, "r") as file:
        file.visit(lambda key: arrays.update({key: file[key][()]}) if isinstance(file[key], h5py.Dataset) else None)
    return arrays


def differences(first: Path, second: Path) -> list[str]:
    a, b = read_arrays(first), read_arrays(second)
    found = [f"{first.name}: key {key} is in only one file" for key in sorted(a.keys() ^ b.keys())]
    for key in sorted(a.keys() & b.keys()):
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != y.shape or x.dtype != y.dtype:
            found.append(f"{first.name}:{key}: {x.dtype}{x.shape} != {y.dtype}{y.shape}")
        elif x.tobytes() != y.tobytes():
            x_bytes, y_bytes = (np.frombuffer(v.tobytes(), np.uint8).reshape(v.size, -1) for v in (x, y))
            index = np.unravel_index(np.flatnonzero((x_bytes != y_bytes).any(axis=1))[0], x.shape)
            found.append(f"{first.name}:{key}{[int(i) for i in index]}: {x[index]!r} != {y[index]!r}")
    return found


def compare_dirs(names: list[str], first: Path, second: Path) -> int:
    found = [line for name in names for line in differences(first / name, second / name)]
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


def finish(args: argparse.Namespace, names: list[str], output_dir: Path) -> int:
    if args.output_dir is not None:
        return 0
    if args.write_golden:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(output_dir / name, GOLDEN_DIR / name)
        print(f"[CHECK] wrote {len(names)} golden files")
        return 0
    return compare_dirs(names, output_dir, GOLDEN_DIR)


def run_twice(names: list[str]) -> int:
    argv = [arg for arg in sys.argv if arg != "--repeat"]
    with tempfile.TemporaryDirectory() as root:
        runs = [Path(root) / f"run_{index}" for index in range(2)]
        for run in runs:
            code = subprocess.run([sys.executable, *argv, "--output-dir", str(run)]).returncode
            if code:
                print(f"[CHECK] FAIL: run exited {code}")
                return code
        return compare_dirs(names, *runs)


def close_app(app, exit_code: int) -> None:
    if sys.exc_info()[1] is not None:
        traceback.print_exc()
    app.close(exit_code)
