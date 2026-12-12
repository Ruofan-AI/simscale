"""Compare two probe_trajectory.py runs: per-joint state and TCP differences, and each run's tracking.

Gate (Phase 2): max joint position difference < 0.01 rad and TCP difference < 2 mm.

    .venv/bin/python scripts/openarm/compare_trajectories.py a.npz b.npz
"""

import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="e.g. arena on Isaac Sim 6.1")
    parser.add_argument("candidate", help="e.g. the simscale port on Isaac Sim 6.2")
    parser.add_argument("--json", help="Write the summary here")
    args = parser.parse_args()
    a, b = np.load(args.reference), np.load(args.candidate)
    names = [str(n) for n in a["names"]]
    if names != [str(n) for n in b["names"]] or not np.array_equal(a["targets"], b["targets"]):
        raise SystemExit("Runs differ in joint order or targets")
    armature = [run["armature"].tolist() if "armature" in run else None for run in (a, b)]
    if armature[0] != armature[1]:
        raise SystemExit(f"Runs differ in joint armature: {armature[0]} vs {armature[1]}")

    dq = np.abs(a["q_phys"] - b["q_phys"])
    first = np.argwhere(dq.max(axis=1) > 0)
    track_a, track_b = a["q"] - a["targets"], b["q"] - b["targets"]
    dpos = np.linalg.norm(a["tcp_pose"][..., :3] - b["tcp_pose"][..., :3], axis=-1)  # (T, 2)
    rot_a = Rotation.from_quat(a["tcp_pose"][..., 3:7].reshape(-1, 4))
    rot_b = Rotation.from_quat(b["tcp_pose"][..., 3:7].reshape(-1, 4))
    drot = np.degrees((rot_a.inv() * rot_b).magnitude()).reshape(dpos.shape)
    deffort = np.abs(a["effort"] - b["effort"])
    hold = slice(0, round(10 / 0.025))  # first 10 s: home hold

    summary = {
        "reference": f"{a['impl']} isaacsim {a['isaacsim']} kd {a['kd'].tolist()}",
        "candidate": f"{b['impl']} isaacsim {b['isaacsim']} kd {b['kd'].tolist()}",
        "armature": armature[0],
        "physics_steps": len(dq),
        "first_differing_physics_step": int(first[0, 0]) if len(first) else None,
        "max_joint_pos_diff_rad": float(dq.max()),
        "max_tcp_pos_diff_mm": float(dpos.max() * 1e3),
        "max_tcp_rot_diff_deg": float(drot.max()),
        "max_arm_effort_diff_nm": float(deffort.max()),
        "finite": bool(np.isfinite(a["q_phys"]).all() and np.isfinite(b["q_phys"]).all()),
        "wall_s": [float(a["wall_s"]), float(b["wall_s"])],
        "per_joint": {
            n: {
                "max_abs_diff_rad": float(dq[:, i].max()),
                "rms_tracking_ref": float(np.sqrt(np.mean(track_a[:, i] ** 2))),
                "rms_tracking_cand": float(np.sqrt(np.mean(track_b[:, i] ** 2))),
                "max_abs_tracking_ref": float(np.abs(track_a[:, i]).max()),
                "max_abs_tracking_cand": float(np.abs(track_b[:, i]).max()),
                "hold_10s_max_dev_ref": float(np.abs(track_a[hold, i]).max()),
                "hold_10s_max_dev_cand": float(np.abs(track_b[hold, i]).max()),
            }
            for i, n in enumerate(names)
        },
    }
    summary["gate_pass"] = summary["max_joint_pos_diff_rad"] < 0.01 and summary["max_tcp_pos_diff_mm"] < 2.0
    print(f"{summary['reference']}\n  vs {summary['candidate']}")
    print(f"first differing physics step: {summary['first_differing_physics_step']} of {len(dq)}")
    print(f"max |dq| {summary['max_joint_pos_diff_rad']:.3e} rad, TCP {summary['max_tcp_pos_diff_mm']:.4f} mm / "
          f"{summary['max_tcp_rot_diff_deg']:.4f} deg, arm effort {summary['max_arm_effort_diff_nm']:.3e} N m, "
          f"gate {'PASS' if summary['gate_pass'] else 'FAIL'}")
    print(f"{'joint':30s} {'max|dq|':>9s} {'rmsTrkRef':>9s} {'rmsTrkCand':>10s} {'maxTrkRef':>9s} {'holdRef':>9s} {'holdCand':>9s}")
    for n, r in summary["per_joint"].items():
        print(f"{n:30s} {r['max_abs_diff_rad']:9.2e} {r['rms_tracking_ref']:9.4f} {r['rms_tracking_cand']:10.4f} "
              f"{r['max_abs_tracking_ref']:9.4f} {r['hold_10s_max_dev_ref']:9.2e} {r['hold_10s_max_dev_cand']:9.2e}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
