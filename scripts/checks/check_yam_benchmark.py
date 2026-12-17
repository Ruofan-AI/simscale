import argparse
import runpy
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch

import check_common

if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check the YAM evaluation benchmark and RGB capture.")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    flags = ["--headless"] if args.headless else []
    if args.repeat:
        for _ in range(2):
            subprocess.run([sys.executable, sys.argv[0], *flags], check=True)
        raise SystemExit(0)

    from simscale.envs import launcher

    script = check_common.REPO_ROOT / "scripts/eval/benchmark_eval_throughput.py"
    sim_flags = [*flags, "--device", "cpu", "--enable_cameras", "--camera_renderer", "isaac_rtx"]
    sim_parser = argparse.ArgumentParser()
    launcher.add_simulation_args(sim_parser)
    sim_args = sim_parser.parse_args(sim_flags)
    warmup, steps = 1, 2
    exit_code = 1
    app = None
    try:
        def reuse_session(requested: argparse.Namespace):
            for key, expected in vars(sim_args).items():
                actual = getattr(requested, key)
                if actual != expected:
                    raise check_common.CheckFailed(f"Benchmark {key}: expected {expected!r}, found {actual!r}")
            return app

        with tempfile.TemporaryDirectory() as folder:
            frame = Path(folder) / "top_camera.png"
            objects = check_common.REPO_ROOT / "objects"
            argv = [
                str(script), *sim_flags, "--task", "PutPotOnCooktop-v0", "--num_envs", "1", "--seed", "0",
                "--asset", f"pot={objects}/Pot_eval/cooking_pot_000000",
                "--asset", f"cooktop={objects}/Cooktop_eval/induction_cooktop_000000",
                "--camera_width", "64", "--camera_height", "64",
                "--warmup_steps", str(warmup), "--num_steps", str(steps), "--capture_frame", str(frame),
            ]
            subprocess.run([sys.executable, *argv], check=True)
            cli_frame = frame.rename(Path(folder) / "cli_top_camera.png")

            app = launcher.launch_app(sim_args)
            from check_yam_overlays import check_png, checked_steps

            check_png(cli_frame)
            with (
                patch.object(sys, "argv", argv),
                patch.object(launcher, "_SimulationSession", side_effect=reuse_session) as launched,
                patch.object(app, "close") as closed,
                checked_steps(warmup + steps),
            ):
                try:
                    runpy.run_path(str(script), run_name="__main__")
                except SystemExit as exc:
                    if exc.code not in (None, 0):
                        raise check_common.CheckFailed(f"Benchmark exited with {exc.code!r}") from exc
            launched.assert_called_once()
            closed.assert_called_once_with()
            check_png(frame)
        exit_code = 0
    finally:
        if app is not None:
            if sys.exception() is not None:
                traceback.print_exc()
            app.close(exit_code)
    raise SystemExit(exit_code)
