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

    def command(self, repeat: bool) -> list[str]:
        flags = [] if self.needs_display else ["--headless"]
        if repeat:
            flags.append("--repeat")
        return [sys.executable, str(CHECKS_DIR / self.file_name), *flags]


CHECKS = (
    Check("check_yam_replay.py"), Check("check_yam_lerobot.py"),
    Check("check_yam_demos.py"), Check("check_yam_mimic.py"),
    Check("check_yam_sysid.py"),
    Check("check_yam_viewports.py", needs_display=True),
    Check("check_yam_teleop.py"), Check("check_yam_policy.py"),
    Check("check_yam_overlays.py"), Check("check_yam_benchmark.py"),
)


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Run available YAM checks, then T11.")
    parser.add_argument("--only", action="extend", type=lambda text: text.split(","),
                        help="Comma-separated check names to run. May be repeated.")
    parser.add_argument("--repeat", action="store_true", help="Run each check twice and compare the runs.")
    args = parser.parse_args()
    available = {check.file_name: check for check in CHECKS if (CHECKS_DIR / check.file_name).is_file()}
    missing = set(args.only or ()) - available.keys()
    if missing:
        parser.error(f"These checks do not exist: {sorted(missing)}")
    if not available:
        parser.error("No YAM checks are available.")
    commands = {name: available[name].command(args.repeat) for name in args.only or available}
    if args.only is None and (REPO_ROOT / "tests" / T11_TEST).is_file():
        commands[T11_TEST] = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", T11_TEST]
    failed = [name for name, command in commands.items() if subprocess.run(command, cwd=REPO_ROOT).returncode]
    for name in commands:
        print(f"[BASELINE] {'FAIL' if name in failed else 'PASS'} {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
