"""Keep only the PutPotOnCooktop episodes that check_pot_placement.py places on the cooktop.

Merges one or more HDF5 files into OUT, renumbering the kept episodes demo_0, demo_1, ...
An episode is kept when it records success and the checker's report marks it on_cooktop,
so the result passes check_pot_placement.py with no disagreements.

    .venv/bin/python scripts/openarm/check_pot_placement.py a.hdf5 b.hdf5 --json placement.json
    .venv/bin/python scripts/mimic/keep_placed.py placed.hdf5 a.hdf5 b.hdf5 --placement placement.json

Use it on teleop saves before annotate_demos.py, and on generate_dataset.py output before the
LeRobot export.
"""

import argparse
import json
from pathlib import Path

import h5py


def keep_placed(out: Path, sources: list[Path], report: dict) -> dict[str, str]:
    """Write OUT with every placed episode of SOURCES; return {new name: "source#old name"}."""
    origin = {}
    with h5py.File(out, "w") as fo:
        data = fo.create_group("data")
        for source in sources:
            episodes = report[str(source)]["episodes"]
            with h5py.File(source, "r") as fi:
                # File attrs carry format_version; without it Isaac Lab reads quaternions as WXYZ.
                for key, value in fi.attrs.items():
                    fo.attrs[key] = value
                for key, value in fi["data"].attrs.items():
                    data.attrs.setdefault(key, value)
                for name in sorted(fi["data"], key=lambda s: int(s.split("_")[-1])):
                    verdict = episodes[name]
                    if verdict["flagged_success"] and verdict["on_cooktop"]:
                        new = f"demo_{len(origin)}"
                        fi.copy(fi["data"][name], data, name=new)
                        origin[new] = f"{source}#{name}"
        data.attrs["total"] = sum(int(data[name].attrs["num_samples"]) for name in data)
        data.attrs["kept_from"] = json.dumps(origin)
    return origin


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--placement", type=Path, required=True,
                        help="check_pot_placement.py --json report covering every source")
    args = parser.parse_args()
    report = json.loads(args.placement.read_text())
    missing = [str(s) for s in args.sources if str(s) not in report]
    if missing:
        raise SystemExit(f"{args.placement} has no verdicts for {missing}; run the checker on the same paths")
    origin = keep_placed(args.out, args.sources, report)
    print(f"kept {len(origin)} placed episode(s) -> {args.out}")


if __name__ == "__main__":
    main()
