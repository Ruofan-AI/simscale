"""Run each YAM baseline check that exists, each in its own process, then the T11 test.

The command exits non-zero when any check or the test fails.
"""

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

CHECKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = CHECKS_DIR.parents[1]
T11_TEST = "test_no_fixed_robot_names.py"


@dataclass(frozen=True)
class Check:
    file_name: str
    needs_display: bool = False


CHECKS = (
    Check("check_yam_replay.py"),
    Check("check_yam_lerobot.py"),
    Check("check_yam_demos.py"),
    Check("check_yam_mimic.py"),
    Check("check_yam_sysid.py"),
    Check("check_yam_viewports.py", needs_display=True),
    Check("check_yam_teleop.py"),
    Check("check_yam_policy.py"),
    Check("check_yam_overlays.py"),
    Check("check_yam_benchmark.py"),
)


def baseline_commands(existing: tuple[Check, ...], only: list[str] | None, repeat: bool,
                      has_t11_test: bool) -> dict[str, list[str]]:
    by_name = {check.file_name: check for check in existing}
    missing = set(only or []) - set(by_name)
    if missing:
        raise ValueError(f"These checks do not exist: {sorted(missing)}")
    commands = {
        check.file_name: [sys.executable, str(CHECKS_DIR / check.file_name)]
        + ([] if check.needs_display else ["--headless"])
        + (["--repeat"] if repeat else [])
        for check in (existing if only is None else [by_name[name] for name in only])
    }
    if only is None and has_t11_test:
        commands[T11_TEST] = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", T11_TEST]
    return commands


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=lambda text: text.split(","), help="Comma-separated check names to run.")
    parser.add_argument("--repeat", action="store_true", help="Run each check twice and compare the runs.")
    args = parser.parse_args()
    existing = tuple(check for check in CHECKS if (CHECKS_DIR / check.file_name).is_file())
    try:
        commands = baseline_commands(existing, args.only, args.repeat, (REPO_ROOT / "tests" / T11_TEST).is_file())
    except ValueError as error:
        parser.error(str(error))
    failed = [name for name, command in commands.items() if subprocess.run(command, cwd=REPO_ROOT).returncode]
    for name in commands:
        print(f"[BASELINE] {'FAIL' if name in failed else 'PASS'} {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
