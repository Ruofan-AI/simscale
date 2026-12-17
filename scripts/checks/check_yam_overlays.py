import argparse
import importlib.metadata
import json
import sys
import tempfile
import traceback
from contextlib import ExitStack, contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import check_common
import numpy as np
import torch
from isaaclab.utils.seed import configure_seed
from PIL import Image

OUTPUT_NAMES = ("yam_overlays.npz",)
TASK = "PutPotOnCooktop-v0"
ASSETS = MappingProxyType({
    "pot": check_common.REPO_ROOT / "objects/Pot_eval/cooking_pot_000000",
    "cooktop": check_common.REPO_ROOT / "objects/Cooktop_eval/induction_cooktop_000000",
})


def check_png(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (64, 64):
            raise check_common.CheckFailed(
                f"{path}: expected 64x64 RGB PNG, found {image.size} {image.mode} {image.format}"
            )
        if image.getbbox() is None:
            raise check_common.CheckFailed(f"{path}: all pixels are black")
        return np.array(image)


@contextmanager
def rendered_frames():
    frame_times_s = {}
    interface = _syntheticdata.acquire_syntheticdata_interface()
    context = omni.usd.get_context()

    def now_s():
        return Fraction(*interface.get_rational_time_of_simulation(context.get_stage_id(), 0))

    def on_frame(event):
        path, numerator, denominator = interface.parse_rendered_simulation_event(
            event["product_path_handle"], event["results"]
        )[:3]
        if denominator > 0:
            frame_times_s[path] = Fraction(numerator, denominator)

    observer = get_eventdispatcher().observe_event(
        observer_name="check_yam_overlays",
        event_name=context.stage_rendering_event_name(omni.usd.StageRenderingEventType.NEW_FRAME),
        on_event=on_frame,
    )
    try:
        yield frame_times_s, now_s
    finally:
        observer.reset()


@contextmanager
def checked_steps(expected_steps: int, *, captures: tuple[Path, ...] = ()):
    print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
    print(f"[CHECK] GPU {torch.cuda.get_device_name(0)}")
    configure_seed(0)
    create_env = task_creation.create_task_environment
    steps = 0
    saved: list[np.ndarray] = []

    def checked_environment(**kwargs):
        env = create_env(seed=0, **kwargs)
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
        cameras = {name: sensor for name, sensor in env.scene.sensors.items() if isinstance(sensor, Camera)}
        if len(cameras) != 3 or "top_camera" not in cameras:
            raise check_common.CheckFailed(f"Expected three YAM cameras including top_camera, found {list(cameras)}")
        step = env.step
        frame_times_s, now_s = patches.enter_context(rendered_frames())

        def checked_save(image, path, *args, **kwargs):
            index = len(saved)
            if index >= len(captures) or Path(path) != captures[index]:
                raise check_common.CheckFailed(f"Capture {index}: unexpected destination {path}")
            top = cameras["top_camera"]
            if top._render_data.render_product.path not in frame_times_s:
                raise check_common.CheckFailed(f"Capture {index}: top camera did not render after step {steps}")
            pixels = top.data.output["rgb"].torch[0, ..., :3].cpu().numpy().copy()
            np.testing.assert_array_equal(np.asarray(image), pixels, err_msg=f"Top camera capture {index}")
            save(image, path, *args, **kwargs)
            saved.append(pixels)
            frame_times_s.clear()

        def checked_step(actions):
            nonlocal steps
            before = {name: camera.frame.torch.item() for name, camera in cameras.items()}
            frame_times_s.clear()
            start_s = now_s()
            result = step(actions)
            for name, camera in cameras.items():
                if frame_times_s.get(camera._render_data.render_product.path, start_s) <= start_s:
                    raise check_common.CheckFailed(f"Step {steps}: {name} did not render")
                after = camera.frame.torch.item()
                if after <= before[name]:
                    raise check_common.CheckFailed(f"Step {steps}: {name} frame {before[name]} to {after}")
            steps += 1
            frame_times_s.clear()
            return result

        if captures:
            save = Image.Image.save
            patches.enter_context(patch.object(Image.Image, "save", checked_save))
        patches.enter_context(patch.object(env, "step", checked_step))
        return env

    with ExitStack() as patches, patch.object(task_creation, "create_task_environment", checked_environment):
        yield saved
    if steps != expected_steps:
        raise check_common.CheckFailed(f"Expected {expected_steps} steps, found {steps}")
    if len(saved) != len(captures):
        raise check_common.CheckFailed(f"Expected {len(captures)} top camera captures, found {len(saved)}")


def run(directory: Path, output: Path) -> None:
    cfg = PlacementCaptureCfg(num_episodes=50, base_seed=0, device="cpu", camera_width=64, camera_height=64,
                              camera_renderer="isaac_rtx")
    paths = tuple(directory / f"top_camera/episode_{i:03d}.png" for i in range(cfg.num_episodes))
    with checked_steps(cfg.num_episodes * cfg.stabilization_steps, captures=paths) as saved:
        capture_placements(TASK, ASSETS.copy(), directory, cfg)

    episodes = json.loads((directory / "manifest.json").read_text())["episodes"]
    if len(episodes) != cfg.num_episodes:
        raise check_common.CheckFailed(f"Expected {cfg.num_episodes} episodes, found {len(episodes)}")
    for index, episode in enumerate(episodes):
        path = paths[index]
        if (episode["episode_index"], episode["seed"], episode["image"]) != (
            index, cfg.base_seed + index, str(path.relative_to(directory))
        ):
            raise check_common.CheckFailed(f"Unexpected entry for episode {index}: {episode}")
        np.testing.assert_array_equal(check_png(path), saved[index], err_msg=str(path))

    arrays = {}
    for role in ASSETS:
        poses = [episode[f"{role}_pose"] for episode in episodes]
        for field, shape in (("position_world_m", (3,)), ("quaternion_world_wxyz", (4,)), ("yaw_world_rad", ())):
            values = np.asarray([pose[field] for pose in poses])
            if values.shape != (cfg.num_episodes, *shape) or values.dtype != np.float64:
                raise check_common.CheckFailed(f"Invalid {role} {field}: {values.dtype} {values.shape}")
            arrays[f"{role}_{field}"] = values
    np.savez(output / OUTPUT_NAMES[0], **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check YAM pot and cooktop placement captures.")
    check_common.add_check_args(parser)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    if args.write_golden:
        raise SystemExit(check_common.run_golden(OUTPUT_NAMES, [sys.argv[0], "--headless"], args))
    if args.output_dir is not None:
        args.output_dir = args.output_dir.parent.resolve() / args.output_dir.name
        if args.output_dir.is_relative_to(check_common.GOLDEN_DIR.resolve()):
            parser.error(f"--output-dir must be outside the golden directory, found {args.output_dir}")
        args.output_dir.mkdir(parents=True)

    from simscale.envs.launcher import add_simulation_args, launch_app

    launcher = argparse.ArgumentParser()
    add_simulation_args(launcher)
    flags = ["--headless"] if args.headless else []
    exit_code = 1
    app = launch_app(launcher.parse_args([*flags, "--device", "cpu", "--enable_cameras", "--camera_renderer", "isaac_rtx"]))
try:
    import omni.usd
    from carb.eventdispatcher import get_eventdispatcher
    from isaaclab.sensors import Camera
    from omni.syntheticdata import _syntheticdata
    from pxr import Usd, UsdGeom

    from simscale.evaluation.overlays import PlacementCaptureCfg, capture_placements
    from simscale.utils import task_creation

    if __name__ == "__main__":
        with tempfile.TemporaryDirectory() as folder:
            output = args.output_dir or Path(folder)
            run(Path(folder), output)
            with nullcontext() if args.output_dir else check_common.golden_files(write=False):
                exit_code = check_common.finish_outputs(OUTPUT_NAMES, output, args)
finally:
    if __name__ == "__main__":
        if sys.exception() is not None:
            traceback.print_exc()
            exit_code = 1
        app.close(exit_code)

if __name__ == "__main__":
    raise SystemExit(exit_code)
