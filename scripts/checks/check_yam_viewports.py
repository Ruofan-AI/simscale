import argparse
import importlib.metadata
import sys
import tempfile
import traceback
from contextlib import ExitStack, closing, nullcontext
from pathlib import Path
from unittest.mock import patch

import check_common
import numpy as np

OUTPUT_NAMES = ("yam_viewports.npz",)
SCENE = "/World/envs/env_0"
ROOTS = (f"{SCENE}/LeftArm", f"{SCENE}/RightArm")
CAMERAS = (f"{SCENE}/TopCamera", *(f"{root}/arm/link_6/wrist_camera" for root in ROOTS))
OBJECTS = check_common.REPO_ROOT / "objects"
YAW_STEP_RAD = 0.02
TIPS_M = (("left_finger", (-0.0908, 0.025, -0.045)), ("right_finger", (-0.025, -0.0907, -0.045)))


def pot_environment(mode: str, **kwargs):
    assets = {"pot": str(OBJECTS / "Pot_eval/cooking_pot_000000"),
              "cooktop": str(OBJECTS / "Cooktop_eval/induction_cooktop_000000")}
    return create_task_environment(task_name="PutPotOnCooktop-v0", assets_instance_paths=assets,
                                   mode=mode, device="cpu", seed=0, init_joint_pos_randomization=0.0,
                                   disable_default_recorder=True, **kwargs)


def gripper_centers_m(arms) -> np.ndarray:
    def tip_m(arm, name, local_m):
        pose = arm.data.body_link_pose_w.torch[0, arm.data.body_names.index(name)].clone()
        return pose[:3] + quat_apply(pose[3:], pose.new_tensor(local_m))

    return torch.stack([sum(tip_m(arm, *tip) for tip in TIPS_M) * 0.5 for arm in arms]).numpy()


def check_beams(env, centers_m: np.ndarray) -> None:
    groups = [UsdGeom.PointInstancer(p) for p in env.sim.stage.Traverse() if p.IsA(UsdGeom.PointInstancer)
              and p.GetName().startswith("GraspBeam") and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible]
    if len(groups) != 1:
        raise check_common.CheckFailed(f"Expected one visible grasp beam group, found {len(groups)}")
    beams, time = groups[0], Usd.TimeCode.Default()
    scales = np.array(beams.GetScalesAttr().Get(), copy=True)
    shape, mask = np.shape(beams.GetPositionsAttr().Get()), beams.ComputeMaskAtTime(time)
    indices, transforms = beams.GetProtoIndicesAttr().Get(), beams.ComputeInstanceTransformsAtTime(time, time)
    if (shape != (2, 3) or scales.shape != (2, 3) or len(indices) != 2 or len(transforms) != 2
            or not (np.isfinite(scales) & (scales > 0)).all() or not all(mask)):
        raise check_common.CheckFailed(f"Invalid beams: {shape=}, {indices=}, {scales=}, {len(transforms)=}, {mask=}")
    positions_m = []
    for i, transform in zip(indices, transforms, strict=True):
        root = env.sim.stage.GetPrimAtPath(beams.GetPrototypesRel().GetTargets()[i])
        cylinders = [(p, c.GetHeightAttr().Get(), c.GetRadiusAttr().Get()) for p in Usd.PrimRange(root)
                     if (c := UsdGeom.Cylinder(p)) and c.ComputeVisibility() != UsdGeom.Tokens.invisible]
        if len(cylinders) != 1 or not all(0 < size_m < np.inf for size_m in cylinders[0][1:]):
            raise check_common.CheckFailed(f"Expected one visible cylinder under {root}, found (prim, height_m, radius_m) {cylinders}")
        cylinder, _, _ = cylinders[0]
        local, _ = UsdGeom.XformCache().ComputeRelativeTransform(cylinder, root)
        matrix = local * transform * beams.ComputeLocalToWorldTransform(time)
        material, _ = UsdShade.MaterialBindingAPI(cylinder).ComputeBoundMaterial()
        shader = material.ComputeSurfaceSource()[0]
        opacity = shader.GetInput("opacity").Get()
        cutoff = threshold.Get() if (threshold := shader.GetInput("opacityThreshold")) else 0.0
        if not 0 < abs(matrix.GetDeterminant()) < np.inf or not 0 < opacity <= 1 or not 0 <= cutoff <= opacity:
            raise check_common.CheckFailed(f"Invalid beam under {root}: {matrix=}, {opacity=}, {cutoff=}")
        positions_m.append(matrix.ExtractTranslation())
    if not any(np.array_equal(order, centers_m) for order in (positions_m, positions_m[::-1])):
        raise check_common.CheckFailed(f"Beam positions {positions_m} differ from gripper centers {centers_m} m")


def check_viewports() -> None:
    with closing(pot_environment("teleoperation", enable_grasp_ray_viz=True)) as env, ExitStack() as stack:
        windows = setup_real_camera_viewports_from_scene(env.scene)
        for window in windows:
            if window is None:
                raise check_common.CheckFailed("Missing teleoperation viewport")
            stack.callback(window.destroy)
        env.reset(seed=0)
        apply_teleop_render_optimizations(env)
        for _ in range(10):
            env.sim.render()
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
        arms = (env.scene["left_arm"], env.scene["right_arm"])
        targets_rad_m = torch.stack([arm.data.joint_pos.torch[:, :7].clone() for arm in arms], dim=1)
        centers_m = [gripper_centers_m(arms)]
        env.sim.add_render_callback("gripper_centers", lambda _: centers_m.append(gripper_centers_m(arms)), order=1)
        stack.callback(env.sim.remove_render_callback, "gripper_centers")
        for step in range(3):
            targets_rad_m[:, :, 0] += YAW_STEP_RAD
            previous_m = centers_m[-1]
            centers_m.clear()
            before = [window.viewport_api.frame_info["frame_number"] for window in windows]
            env.step(targets_rad_m.flatten(1).clone())
            for camera, window, frame in zip(CAMERAS, windows, before, strict=True):
                api = window.viewport_api
                if str(api.camera_path) != camera or not UsdGeom.Camera.Get(env.sim.stage, camera):
                    raise check_common.CheckFailed(f"Expected camera {camera}, found {api.camera_path}")
                if (after := api.frame_info["frame_number"]) <= frame:
                    raise check_common.CheckFailed(f"Step {step}: {camera} frame {frame} to {after}")
            if not centers_m or (centers_m[-1] == previous_m).all(axis=1).any():
                raise check_common.CheckFailed(f"Step {step}: expected new positions for both grippers, got {centers_m}")
            check_beams(env, centers_m[-1])
        print("[CHECK] Three camera viewports advanced and each gripper had one beam in all three steps")


def material_state(stage):
    return {prop.GetPath(): prop.GetTargets() if isinstance(prop, Usd.Relationship) else prop.Get()
            for root in ROOTS for prim in Usd.PrimRange(stage.GetPrimAtPath(root))
            for prop in prim.GetAuthoredProperties() if prop.GetName().startswith(("inputs:", "material:binding"))}


def changed_prims() -> dict[str, np.ndarray]:
    def measure(paths, owner, name):
        operation = getattr(owner, name)

        def measured(*args):
            before = material_state(env.sim.stage)
            result = operation(*args)
            after = material_state(env.sim.stage)
            paths.update(str(p.GetPrimPath()) for p in before.keys() | after.keys() if before.get(p) != after.get(p))
            return result
        return patch.object(owner, name, measured)

    property_paths, tint_paths = set(), set()
    materials = {"randomize_robot_arms": True, "tint_workstation_and_robots": {"enabled": True}}
    with closing(pot_environment("replay", enable_domain_randomization=True, material_replacement=False, material_properties=True,
                                config_overrides={"domain_randomization": {"materials": materials}})) as env:
        with measure(property_paths, events.MaterialPropertyRandomizer, "apply"), \
                measure(tint_paths, events, "_apply_color_tint_recursive"):
            env.reset(seed=0)
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
    changes = dict(properties=np.asarray(sorted(property_paths)), tint=np.asarray(sorted(tint_paths)))
    for kind, paths in changes.items():
        for root in ROOTS:
            if not any(path.startswith(root + "/") for path in paths):
                raise check_common.CheckFailed(f"{kind} changed no material under {root}")
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check YAM camera viewports and arm materials.")
    check_common.add_check_args(parser)
    args = parser.parse_args()
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    if args.write_golden:
        raise SystemExit(check_common.run_golden(OUTPUT_NAMES, [sys.argv[0]], args))
    if args.output_dir:
        args.output_dir = args.output_dir.parent.resolve() / args.output_dir.name
        if args.output_dir.is_relative_to(check_common.GOLDEN_DIR.resolve()):
            parser.error(f"--output-dir must be outside the golden directory, found {args.output_dir}")
        args.output_dir.mkdir(parents=True)

    import torch
    from simscale.envs.launcher import add_simulation_args, launch_app

    add_simulation_args(parser)
    app = launch_app(parser.parse_args(["--device", "cpu", "--enable_cameras", "--camera_renderer", "isaac_rtx"]))
    exit_code = 1
    try:
        from isaaclab.utils.math import quat_apply
        from pxr import Usd, UsdGeom, UsdShade
        from simscale.domain_randomization import events
        from simscale.teleoperation.portal_server import apply_teleop_render_optimizations
        from simscale.utils.perception import setup_real_camera_viewports_from_scene
        from simscale.utils.task_creation import create_task_environment

        print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}\n[CHECK] GPU {torch.cuda.get_device_name(0)}")
        check_viewports()
        with tempfile.TemporaryDirectory() as temporary:
            output = args.output_dir or Path(temporary)
            np.savez(output / OUTPUT_NAMES[0], **changed_prims())
            with nullcontext() if args.output_dir else check_common.golden_files(write=False):
                exit_code = check_common.finish_outputs(OUTPUT_NAMES, output, args)
    finally:
        if sys.exception() is not None:
            traceback.print_exc()
            exit_code = 1
        app.close(exit_code)
    raise SystemExit(exit_code)
