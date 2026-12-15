"""Run each YAM baseline check that exists, each in its own process, then the T11 test.

The command exits non-zero when any check or the test fails.
"""

import argparse
import subprocess
import sys
from pathlib import Path

CHECKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = CHECKS_DIR.parents[1]
CHECKS = [
    "check_yam_replay.py",
    "check_yam_lerobot.py",
    "check_yam_demos.py",
    "check_yam_mimic.py",
    "check_yam_sysid.py",
    "check_yam_viewports.py",
    "check_yam_teleop.py",
    "check_yam_policy.py",
    "check_yam_overlays.py",
    "check_yam_benchmark.py",
]
NEEDS_DISPLAY = {"check_yam_viewports.py"}
T11_TEST = "test_no_fixed_robot_names.py"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--only", type=lambda text: text.split(","), help="Comma-separated check names to run.")
parser.add_argument("--repeat", action="store_true", help="Run each check twice and compare the runs.")
args = parser.parse_args()
existing = [name for name in CHECKS if (CHECKS_DIR / name).is_file()]
missing = set(args.only or []) - set(existing)
if missing:
    parser.error(f"These checks do not exist: {sorted(missing)}")

commands = {
    name: [sys.executable, str(CHECKS_DIR / name)]
    + ([] if name in NEEDS_DISPLAY else ["--headless"])
    + (["--repeat"] if args.repeat else [])
    for name in (args.only or existing)
}
if args.only is None and (REPO_ROOT / "tests" / T11_TEST).is_file():
    commands[T11_TEST] = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", T11_TEST]

failed = [name for name, command in commands.items() if subprocess.run(command, cwd=REPO_ROOT).returncode]
for name in commands:
    print(f"[BASELINE] {'FAIL' if name in failed else 'PASS'} {name}")
sys.exit(1 if failed else 0)
