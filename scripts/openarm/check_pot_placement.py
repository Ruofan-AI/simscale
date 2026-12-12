"""Check each PutPotOnCooktop HDF5 episode's final pot pose against the cooktop, independently of the task code.

A pot rests on the cooktop when, in the episode's last recorded state:
  support  the pot centre lies over the cooktop's top face (cooktop frame, asset half extents),
  contact  the pot's bottom is within --gap_m of the cooktop's top surface,
  upright  the pot's z axis is within --tilt_rad of vertical,
  still    the pot's displacement over the last --still_window_s, divided by that time, is
           under --speed_mps. Contact chatter makes one tick's velocity sample jump while the
           pose stays put, so the speed comes from the pose.
The script compares that verdict with each episode's `success` attr: the task's verdict, which
MimicGen generation and teleop saves both record.

    .venv/bin/python scripts/openarm/check_pot_placement.py generated.hdf5 [--json out.json]

Exit status is 1 when any recorded success disagrees with the geometry, and 2 when an
episode records no success to compare with.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def asset_bounds(objects_root: Path, instance: str) -> tuple[np.ndarray, np.ndarray]:
    size = json.loads((objects_root / instance / "asset_size.json").read_text())
    return np.asarray(size["min"], dtype=float), np.asarray(size["max"], dtype=float)


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def placement(pot, speed, cooktop, pot_bounds, cooktop_bounds, args) -> dict:
    """Judge one pot pose (xyz + quat xyzw), its speed (m/s), and the cooktop pose."""
    pot, cooktop = (np.asarray(v, dtype=float) for v in (pot, cooktop))
    pot_rot, cooktop_rot = quat_xyzw_to_matrix(pot[3:]), quat_xyzw_to_matrix(cooktop[3:])

    local = cooktop_rot.T @ (pot[:3] - cooktop[:3])
    cooktop_min, cooktop_max = cooktop_bounds
    support = bool(cooktop_min[0] <= local[0] <= cooktop_max[0] and cooktop_min[1] <= local[1] <= cooktop_max[1])

    pot_bottom = pot[2] + pot_rot[2] @ np.array([0.0, 0.0, pot_bounds[0][2]])
    cooktop_top = cooktop[2] + cooktop_max[2]
    gap = float(pot_bottom - cooktop_top)
    tilt = float(math.acos(np.clip(pot_rot[2, 2], -1.0, 1.0)))
    speed = float(speed)

    return {
        "on_cooktop": bool(support and abs(gap) <= args.gap_m and tilt <= args.tilt_rad and speed <= args.speed_mps),
        "pot_in_cooktop_frame_m": [round(float(v), 4) for v in local],
        "support": support,
        "bottom_gap_m": round(gap, 4),
        "tilt_rad": round(tilt, 4),
        "speed_mps": round(speed, 4),
    }


def final_speed(positions: np.ndarray, step_dt: float, window_s: float) -> float:
    """Mean speed (m/s) over the last ``window_s``, from the recorded positions."""
    ticks = min(len(positions) - 1, max(1, round(window_s / step_dt)))
    if ticks < 1:
        return 0.0
    return float(np.linalg.norm(positions[-1] - positions[-1 - ticks]) / (ticks * step_dt))


def check_episode(ep: h5py.Group, step_dt: float, pot_bounds, cooktop_bounds, args) -> dict:
    flagged = ep.attrs.get("success")
    pot = ep["states/rigid_object/pot/root_pose"]
    return {
        "steps": int(ep["actions"].shape[0]),
        "flagged_success": None if flagged is None else bool(flagged),
        **placement(
            pot[-1],
            final_speed(pot[:, :3], step_dt, args.still_window_s),
            ep["states/rigid_object/cooktop/root_pose"][-1],
            pot_bounds, cooktop_bounds, args,
        ),
    }


def add_threshold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--objects_root", type=Path, default=REPO / "objects")
    parser.add_argument("--gap_m", type=float, default=0.015)
    parser.add_argument("--tilt_rad", type=float, default=0.1)
    parser.add_argument("--speed_mps", type=float, default=0.05)
    parser.add_argument("--still_window_s", type=float, default=0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("hdf5", nargs="+")
    add_threshold_args(parser)
    parser.add_argument("--json")
    args = parser.parse_args()

    report = {}
    for path in args.hdf5:
        with h5py.File(path, "r") as f:
            instances = json.loads(f["data"].attrs["ASSETS_INSTANCE_PATHS"])
            pot_bounds = asset_bounds(args.objects_root, instances["pot"])
            cooktop_bounds = asset_bounds(args.objects_root, instances["cooktop"])
            step_dt = float(json.loads(f["data"].attrs["env_args"])["step_dt"])
            episodes = {
                name: check_episode(ep, step_dt, pot_bounds, cooktop_bounds, args)
                for name, ep in sorted(f["data"].items(), key=lambda kv: int(kv[0].split("_")[-1]))
            }
        unlabeled = [name for name, e in episodes.items() if e["flagged_success"] is None]
        report[path] = {
            "episodes": episodes,
            "flagged_success": sum(bool(e["flagged_success"]) for e in episodes.values()),
            "verified_on_cooktop": sum(e["on_cooktop"] for e in episodes.values()),
            "unlabeled": unlabeled,
            "disagreements": [name for name, e in episodes.items()
                              if e["flagged_success"] is not None and e["flagged_success"] != e["on_cooktop"]],
        }
        for name, e in episodes.items():
            print(path.rsplit("/", 1)[-1], name, json.dumps(e))
        print(f"{path}: flagged={report[path]['flagged_success']} verified={report[path]['verified_on_cooktop']} "
              f"disagreements={report[path]['disagreements']}")
        if unlabeled:
            print(f"{path}: ERROR {len(unlabeled)} episode(s) record no success attr, so nothing to compare: "
                  f"{unlabeled}", file=sys.stderr)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    if any(r["unlabeled"] for r in report.values()):
        raise SystemExit(2)
    raise SystemExit(1 if any(r["disagreements"] for r in report.values()) else 0)


if __name__ == "__main__":
    main()
