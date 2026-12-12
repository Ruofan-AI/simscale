"""Drive the calibrated controller with prescribed inputs (no Kit, no PhysX) and save its efforts.

Run with arena's implementation in arena's venv and with the simscale port in
simscale's venv, then compare the two NPZ files. Any difference comes from the
controller code or its numeric stack (pinocchio, numpy), never from PhysX.

    runtime/arena/.venv/bin/python -I scripts/openarm/controller_trace.py --impl arena --output a.npz
    .venv/bin/python scripts/openarm/controller_trace.py --impl port --output s.npz
    .venv/bin/python scripts/openarm/controller_trace.py --compare a.npz s.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ARENA_SRC = str(Path.home() / "Romoya/romoya-issac-arena/src")
SIMSCALE_ROOT = str(Path(__file__).resolve().parents[2])
HOME = np.array([0, 0, 0, np.pi / 2, 0, 0, 0], float)


def streams(impl, profile_kd):
    if impl == "arena":
        sys.path.insert(0, ARENA_SRC)
        from romoya_cooking_arena.robots.calibrated.response import Response
        from romoya_cooking_arena.robots.calibrated.stream import EndpointStream
    else:
        sys.path.insert(0, SIMSCALE_ROOT)
        from simscale.robot.openarm.response import Response
        from simscale.robot.openarm.stream import EndpointStream
    out = {}
    for side in ("left", "right"):
        stream = EndpointStream(Response.from_assets(side), HOME)
        stream.response.kd[:2] = profile_kd  # what arena's vr_drive.apply_profile does for explicit arms
        out[side] = stream
    return out


def trace(impl, profile_kd):
    """Arena's check_calibrated_controller.py input pattern, 16 s at 1 kHz, saturation at the end."""
    result = {}
    for side, stream in streams(impl, profile_kd).items():
        efforts = np.zeros((16000, 7))
        for tick in range(16000):
            frame = tick // 25

            def endpoint(index):
                if index < 0:
                    return HOME.copy()
                phase = min((index + 1) * 0.025, 2.0)
                if index >= 440:
                    phase = max(0.0, 2.0 - ((index - 440 + 1) * 0.025))
                return HOME + np.sin(np.arange(7) + 0.5) * phase * 0.06

            goal = endpoint(frame)
            velocity = (goal - endpoint(frame - 1)) / 0.025
            measured = goal - 0.006 * np.cos(np.arange(7))
            if tick >= 14000:
                measured = measured + np.where(np.arange(7) % 2, 2.0, -2.0)
            efforts[tick] = stream.advance(goal, measured, velocity)
        result[side] = efforts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=("arena", "port"))
    parser.add_argument("--profile_kd", type=float, default=30.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", nargs=2, type=Path)
    args = parser.parse_args()
    if args.compare:
        a, b = (np.load(p) for p in args.compare)
        for side in ("left", "right"):
            diff = np.abs(a[side] - b[side])
            first = np.argwhere(diff.max(axis=1) > 0)
            print(f"{side}: max |effort diff| {diff.max():.3e} N m, "
                  f"first differing tick {int(first[0, 0]) if len(first) else None}, "
                  f"per joint {np.array2string(diff.max(axis=0), precision=2)}")
        return
    import pinocchio

    np.savez(args.output, **trace(args.impl, args.profile_kd), pinocchio=pinocchio.__version__, numpy=np.__version__)
    print(f"{args.impl}: pinocchio {pinocchio.__version__}, numpy {np.__version__} -> {args.output}")


if __name__ == "__main__":
    main()
