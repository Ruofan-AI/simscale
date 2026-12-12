"""Static clearance between the mounted OpenArm and a workstation's collision prims (no PhysX).

Places every robot collision prim with the USD-built FK at a joint configuration
(default: home with open fingers) and the configured root pose, then reports each
workstation collision prim whose world box overlaps a robot collision box, with the
overlap depth along each axis. Boxes are world-aligned bounds of the oriented
collision bounds, so an overlap here is necessary, not sufficient, for contact.

    .venv/bin/python scripts/openarm/workstation_clearance.py \
        --workstation simscale/robot/yam/workstation/workstation_table_collision.usda
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def box_corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workstation", required=True)
    parser.add_argument("--robot", default="openarm")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from pxr import Usd, UsdGeom, UsdPhysics
    from usd_fk import UsdChain

    from simscale.robot.spec import get_robot

    spec = get_robot(args.robot)
    (name,) = spec.articulations
    usd = os.path.expandvars(os.path.expanduser(spec.raw["articulations"][name]["usd"]))
    root = np.eye(4)
    root[:3, 3] = spec.articulations[name].position
    q = {}
    for m in spec.manipulators:
        q.update(zip(m.arm_joints, m.home))
        q.update({joint: m.gripper.open for joint in m.gripper.joints})

    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]
    chain = UsdChain(usd)
    robot = Usd.Stage.Open(usd)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
    robot_boxes = []
    for prim in robot.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        body = prim
        while not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        local = cache.ComputeRelativeBound(prim, body)
        box = local.GetRange()
        matrix = np.array(local.GetMatrix()).T
        corners = (matrix[:3, :3] @ box_corners(box.GetMin(), box.GetMax()).T).T + matrix[:3, 3]
        world = root @ chain.fk(body.GetName(), q)
        corners = (world[:3, :3] @ corners.T).T + world[:3, 3]
        robot_boxes.append((str(prim.GetPath()), corners.min(0), corners.max(0)))

    station = Usd.Stage.Open(args.workstation)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
    overlaps, station_prims = [], 0
    for prim in station.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        station_prims += 1
        bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = np.array(bound.GetMin()), np.array(bound.GetMax())
        for path, rlo, rhi in robot_boxes:
            depth = np.minimum(hi, rhi) - np.maximum(lo, rlo)
            if (depth > 0).all():
                overlaps.append({"workstation": str(prim.GetPath()), "robot": path,
                                 "overlap_xyz_m": depth.round(4).tolist()})

    lo = np.min([b[1] for b in robot_boxes], axis=0)
    hi = np.max([b[2] for b in robot_boxes], axis=0)
    body = next(b for b in robot_boxes if "body_link" in b[0])
    report = {
        "workstation": str(Path(args.workstation).resolve()), "root_position": root[:3, 3].tolist(),
        "joint_positions": q, "workstation_collision_prims": station_prims,
        "robot_collision_bounds": {"min": lo.round(4).tolist(), "max": hi.round(4).tolist()},
        "body_link_collision_bounds": {"min": body[1].round(4).tolist(), "max": body[2].round(4).tolist()},
        "overlaps": overlaps,
    }
    text = json.dumps(report, indent=1)
    if args.output:
        args.output.write_text(text)
    print(json.dumps({k: report[k] for k in ("workstation", "workstation_collision_prims", "robot_collision_bounds",
                                              "body_link_collision_bounds", "overlaps")}, indent=1))


if __name__ == "__main__":
    main()
