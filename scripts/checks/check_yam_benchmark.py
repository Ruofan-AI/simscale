import argparse
import importlib.util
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

    script = check_common.REPO_ROOT / "scripts/eval/benchmark_eval_throughput.py"
    spec = importlib.util.spec_from_file_location(script.stem, script)
    benchmark = importlib.util.module_from_spec(spec)
    warmup, steps = 1, 2
    exit_code = 1
    try:
        with tempfile.TemporaryDirectory() as folder:
            frame = Path(folder) / "top_camera.png"
            objects = check_common.REPO_ROOT / "objects"
            argv = [
                str(script), *flags, "--task", "PutPotOnCooktop-v0", "--num_envs", "1", "--device", "cpu", "--seed", "0",
                "--asset", f"pot={objects}/Pot_eval/cooking_pot_000000",
                "--asset", f"cooktop={objects}/Cooktop_eval/induction_cooktop_000000",
                "--enable_cameras", "--camera_renderer", "isaac_rtx", "--camera_width", "64", "--camera_height", "64",
                "--warmup_steps", str(warmup), "--num_steps", str(steps), "--capture_frame", str(frame),
            ]
            with patch.object(sys, "argv", argv):
                spec.loader.exec_module(benchmark)
                from check_yam_overlays import check_png, checked_steps

                with (
                    checked_steps(benchmark, warmup + steps),
                    patch.object(benchmark.simulation_app, "close") as closed,
                ):
                    benchmark.main()
                closed.assert_called_once_with()
                check_png(frame)
        exit_code = 0
    finally:
        if hasattr(benchmark, "simulation_app"):
            if sys.exception() is not None:
                traceback.print_exc()
            benchmark.simulation_app.close(exit_code)
    raise SystemExit(exit_code)
