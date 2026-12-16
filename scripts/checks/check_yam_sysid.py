import argparse
import importlib.metadata
import subprocess
import sys
import tempfile
import traceback
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import check_common
import h5py
import numpy as np

RECORDING = check_common.GOLDEN_DIR / "yam_replay.hdf5"
OUTPUT_NAMES = ("yam_sysid.npz",)
CONTROL_HZ = 30
LIFT_START = 8 * CONTROL_HZ
LIFT_SAMPLES = 2 * CONTROL_HZ + 1


class ArmOffset(Enum):
    left = 0
    right = 7


def write_recordings(recording: Path, folder: Path) -> None:
    with h5py.File(recording, "r") as file:
        demo = file["data/demo_0"]
        states = slice(LIFT_START - 1, LIFT_START - 1 + LIFT_SAMPLES)
        commands = slice(LIFT_START, LIFT_START + LIFT_SAMPLES)
        for column in ArmOffset:
            side, offset = column.name, column.value
            arm = demo[f"states/articulation/{side}_arm"]
            np.savez(folder / f"{side}.npz", side=side, t=np.arange(LIFT_SAMPLES) / CONTROL_HZ,
                     q=arm["joint_position"][states, :6], qd=arm["joint_velocity"][states, :6],
                     q_des=demo["processed_actions"][commands, offset:offset + 6],
                     kp=[50, 50, 50, 30, 15, 15], kd=[3, 3, 3, 1, 1, 1])


def check_fits(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        write_recordings(args.recording or RECORDING, root)
        results = {}
        for side in ArmOffset.__members__:
            output = root / side
            subprocess.run([sys.executable, __file__, "--headless", "--side", side,
                            "--output-dir", str(output)], check=True)
            fit = check_common.read_arrays(output / f"{side}_fit.npz")
            for name, shape in (("kp", (6,)), ("kd", (6,)), ("cost", ())):
                if fit[name].shape != shape:
                    raise check_common.CheckFailed(f"{side} {name}: expected {shape}, found {fit[name].shape}")
                results[f"{side}_{name}"] = fit[name]
        output = args.output_dir or root
        np.savez(output / OUTPUT_NAMES[0], **results)
        return check_common.finish_outputs(OUTPUT_NAMES, output, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check YAM gain fits on both arms.")
    check_common.add_check_args(parser)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--recording", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--side", choices=ArmOffset.__members__, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.recording or args.side) and args.output_dir is None:
        parser.error("--recording and --side require --output-dir")
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    if args.write_golden:
        argv = [sys.argv[0], "--headless", "--recording", str(RECORDING)]
        raise SystemExit(check_common.run_golden(OUTPUT_NAMES, argv, args))
    if args.output_dir:
        args.output_dir = args.output_dir.parent.resolve() / args.output_dir.name
        if args.output_dir.is_relative_to(check_common.GOLDEN_DIR.resolve()):
            parser.error(f"--output-dir must be outside the golden directory, found {args.output_dir}")
        args.output_dir.mkdir(parents=True)
    if not args.side:
        with nullcontext() if args.output_dir else check_common.golden_files(write=False):
            raise SystemExit(check_fits(args))

    sys.path.insert(0, str(check_common.REPO_ROOT / "scripts"))
    import fit_sim_gains_isaaclab as fitter
    import torch
    from simscale.envs.launcher import launch_app

    path = args.output_dir.parent / f"{args.side}.npz"
    base = [fitter.__file__, "--headless", "--device", "cpu", "--camera_renderer", "isaac_rtx",
            "--task", "yam", "--arm_side", args.side, "--output_dir", str(args.output_dir)]
    with patch.object(sys, "argv", [*base, "--test"]):
        test_args = fitter.parse_args()
    with patch.object(sys, "argv", [*base, "--real_npzs", str(path), "--control_hz", str(CONTROL_HZ),
                                   "--trim_start", "0", "--trim_end", "0", "--lm_iters", "2"]):
        fit_args = fitter.parse_args()
        app = launch_app(fit_args)
    exit_code = 1
    try:
        from isaaclab.utils.seed import configure_seed
        from pxr import Usd, UsdGeom
        from simscale.sysid.isaaclab import ArmRollout

        print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
        print(f"[CHECK] GPU {torch.cuda.get_device_name(0)}")
        configure_seed(0)
        sim, arm, metadata = fitter.fixture(fit_args)
        rollout = ArmRollout(sim, arm)
        check_common.assert_layer_units(rollout.sim.stage, Usd, UsdGeom)
        errors = fitter.check_rollout(rollout, test_args)
        if not all(np.isfinite(value).all() for value in errors.values()):
            raise check_common.CheckFailed(f"{args.side}: nonfinite rollout errors {errors}")
        print(f"[CHECK] {args.side}: {errors}", flush=True)
        fitter.fit_recording(path, fit_args, rollout, metadata, args.output_dir)
        exit_code = 0
    finally:
        if sys.exception() is not None:
            traceback.print_exc()
        app.close(exit_code)
    raise SystemExit(exit_code)
