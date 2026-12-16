r"""Record demonstrations with Meta Quest controllers, in process (ported from romoya-issac-arena).

The scene stays frozen until the operator starts an episode. Controls:

  Grip (squeeze)   clutch: release, then squeeze, to move that arm
  Trigger          close the gripper
  Right A / key A  start recording
  Right B / key B  save the episode (only if the task succeeded, unless --save-failures)
  Left X / key X   discard the episode and reset; headset Reset does the same
  Key Q, Ctrl-C    quit (discards an unsaved episode)

Every tick's controller input is logged to <data_output_dir>/<data_output_filename>.controller_log.npz.
``--input log --controller-log PATH`` replays it and reproduces the recorded actions.

  OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python scripts/teleop_quest.py --input quest --livestream 2 \
    --asset pot=objects/Pot_eval/cooking_pot_000000 \
    --asset cooktop=objects/Cooktop_eval/induction_cooktop_000000 \
    --data_output_dir /tmp/quest --data_output_filename openarm_pot
"""

import argparse
import json
import os
import signal
import time
import traceback
from contextlib import ExitStack

from simscale.envs.launcher import add_simulation_args, launch_app

from simscale.configs import parse_asset_args, resolve_assets, resolve_device, robot_overrides

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="PutPotOnCooktop-v0")
parser.add_argument("--asset", action="append", default=[], metavar="NAME=PATH",
                    help="Object asset instance dir, one per object (overrides the task YAML)")
parser.add_argument("--robot", default="openarm", help="A configs/robot/<name>.yaml")
parser.add_argument("--input", choices=("quest", "synthetic", "log"), default="quest")
parser.add_argument("--controller-log", help="Controller log to replay with --input log")
parser.add_argument("--data_output_dir", required=True)
parser.add_argument("--data_output_filename", default="quest_teleop")
parser.add_argument("--steps", type=int, default=0, help="Stop after this many stepped ticks (0: no limit)")
parser.add_argument("--save-failures", action="store_true", help="Save episodes whose task did not succeed")
parser.add_argument("--gain", type=float, default=1.0, help="Controller-to-tool translation gain")
parser.add_argument("--xr-anchor-yaw-deg", type=float, default=0.0,
                    help="XR anchor yaw added to the robot root yaw; calibrate so pushing forward moves the TCP +x")
parser.add_argument("--orientation-mode", choices=("relative",), default="relative")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--snapshot", help="Save the desktop view (what the livestream shows) to this PNG at startup")
add_simulation_args(parser)
parser.set_defaults(device=None)
args = parser.parse_args()
if args.input == "log" and not args.controller_log:
    parser.error("--input log needs --controller-log")
if args.input == "quest":
    args.xr = True
# Each rendered frame wakes every idle TBB worker (one per CPU), and they spin before sleeping.
# At 40 frames/s about 15 workers stay ~70% busy on the main thread's core siblings, slowing
# its physics about 40%. Two threads leave the frame time unchanged and the tick back at its
# headless cost.
TBB_THREADS = "--/plugins/omni.tbb.globalcontrol/maxThreadCount"
if TBB_THREADS not in (args.kit_args or ""):
    args.kit_args = f"{args.kit_args or ''} {TBB_THREADS}=2".strip()
overrides = robot_overrides(args.robot)
args.device = resolve_device(args.task, "teleoperation", args.device, overrides)
simulation_app = launch_app(args)

import numpy as np
import torch

from simscale.teleoperation.quest.driver import JointPositionTeleop
from simscale.teleoperation.quest.environment import make_environment
from simscale.teleoperation.quest.loop import Command, ControllerLog, Phase, run_session
from simscale.teleoperation.quest.sources import LogSource, QuestSource, SyntheticSource

DESKTOP_CAMERA = "/World/DesktopCamera"


def cuda_probe():
    try:
        return torch.ones(1, device="cuda").add_(1).item()
    except Exception as error:  # report, do not stop: the sim itself runs on the CPU
        return f"{type(error).__name__}: {error}"


def desktop_camera_view(env, objects):
    """``(eye, target)`` in the world: behind and above the robot, looking down at the task objects
    over both arms (from lower, the robot's column hides the objects)."""
    articulation = next(iter(env.robot.spec.articulations))
    x, y, z = env.scene[articulation].data.root_link_pose_w.torch[0, :3].tolist()
    target = np.mean([env.scene[name].data.root_pos_w.torch[0].tolist() for name in objects], axis=0)
    return (x - 0.7, y, z + 1.1), tuple(target.tolist())


def show_desktop_view(env, objects):
    """Point /World/DesktopCamera at the task, make it the viewport camera, and mirror the viewport to XR."""
    import carb.settings
    import omni.usd
    from pxr import Gf, UsdGeom

    eye, target = desktop_camera_view(env, objects)
    stage = omni.usd.get_context().get_stage()
    camera = UsdGeom.Camera.Define(stage, DESKTOP_CAMERA)
    # The 50 mm default (about 24 degrees) frames only the pot and cooktop. 14 mm on the
    # default 20.955 mm aperture (about 73 degrees) also shows both arms.
    camera.CreateFocalLengthAttr().Set(14.0)
    # A new camera's default near plane is 1 m, which clips the arm links in front of it.
    camera.CreateClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
    xform = UsdGeom.Xformable(camera)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
    carb.settings.get_settings().set("/persistent/xr/mirror/displayMode", "viewport")
    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
    except ImportError:
        viewport = None
    if viewport is None:
        print("[quest] no active viewport; desktop camera not bound", flush=True)
        return None
    viewport.set_active_camera(DESKTOP_CAMERA)
    print(f"[quest] desktop camera {DESKTOP_CAMERA} eye {eye} target {target}", flush=True)
    return viewport


def save_snapshot(env, viewport, path):
    """Render the desktop view and write it to ``path``."""
    from omni.kit.viewport.utility import capture_viewport_to_file

    for _ in range(10):
        env.sim.render()
    capture_viewport_to_file(viewport, path)
    for _ in range(10):
        env.sim.render()
    print(f"[quest] desktop view saved to {path}", flush=True)


def keyboard_controls(commands):
    """Kit keyboard A/B/X/Q append commands; None without an app window (headless)."""
    import carb.input

    try:
        import omni.appwindow
    except ImportError:  # headless Kit loads no app window extension
        return None
    window = omni.appwindow.get_default_app_window()
    if window is None:
        return None
    interface = carb.input.acquire_input_interface()
    keys = {
        carb.input.KeyboardInput.A: Command.START,
        carb.input.KeyboardInput.B: Command.SAVE,
        carb.input.KeyboardInput.X: Command.DISCARD,
        carb.input.KeyboardInput.Q: Command.QUIT,
    }

    def callback(event, *_):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS and event.input in keys:
            commands.append(keys[event.input])
        return True

    keyboard = window.get_keyboard()
    subscription = interface.subscribe_to_keyboard_events(keyboard, callback)
    return lambda: interface.unsubscribe_to_keyboard_events(keyboard, subscription)


def main(resources):
    print(f"[quest] torch CUDA probe: {cuda_probe()}; LD_PRELOAD={os.environ.get('LD_PRELOAD', '')!r}", flush=True)
    assets = resolve_assets(args.task, cli_assets=parse_asset_args(args.asset))
    if not assets:
        raise SystemExit("No object assets specified. Pass --asset NAME=PATH per object.")
    os.makedirs(args.data_output_dir, exist_ok=True)
    env, wrapper = make_environment(
        args.task, assets, overrides=overrides, device=args.device, seed=args.seed,
        output_dir=args.data_output_dir, output_filename=args.data_output_filename, grasp_ray_viz=not args.headless,
    )
    resources.callback(env.close)
    resources.callback(wrapper.close)
    viewport = show_desktop_view(env, assets)
    if args.snapshot and viewport is not None:
        save_snapshot(env, viewport, args.snapshot)
    driver = JointPositionTeleop(env, gain=args.gain)

    meta = {"task": args.task, "robot": env.robot.spec.name, "assets": assets, "seed": args.seed,
            "gain": args.gain, "save_failures": args.save_failures}
    if args.input == "quest":
        source = QuestSource(env, anchor_yaw_deg=args.xr_anchor_yaw_deg,
                             on_first_packet=lambda: show_desktop_view(env, assets))
    elif args.input == "synthetic":
        source = SyntheticSource(length=args.steps or 600)
    else:
        source = LogSource(args.controller_log, meta)
    resources.callback(source.close)
    keyboard = []
    unsubscribe = keyboard_controls(keyboard)
    if unsubscribe is not None:
        resources.callback(unsubscribe)

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    print(f"[quest] robot {env.robot.spec.name}, step_dt {env.step_dt}, physics_dt {env.physics_dt}, "
          f"action dim {env.robot.layout.dim}, input {args.input}", flush=True)
    print(f"SIMSCALE_QUEST_READY phase={Phase.IDLE.value}", flush=True)
    started = time.monotonic()
    summary = run_session(
        env, wrapper, driver, source, log=ControllerLog(meta), output_dir=args.data_output_dir,
        log_name=f"{args.data_output_filename}.controller_log.npz", keyboard=keyboard, steps=args.steps,
        save_failures=args.save_failures, is_running=simulation_app.is_running,
    )
    summary["wall_s"] = time.monotonic() - started
    print("[quest] session " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    try:
        with ExitStack() as resources:
            main(resources)
    except Exception:
        traceback.print_exc()  # Kit's shutdown exits the process before Python would print it
        raise
    finally:
        simulation_app.close()
