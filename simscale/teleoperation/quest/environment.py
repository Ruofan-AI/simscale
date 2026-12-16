"""The recording environment every Quest input source drives; import after Kit starts."""

from simscale.teleoperation import TeleopManagerWrapper
from simscale.utils.replay import warm_up_physics
from simscale.utils.task_creation import create_task_environment


def make_environment(task, assets, *, overrides, device, seed, output_dir, output_filename, grasp_ray_viz):
    """The task env in teleoperation mode and its HDF5 recorder wrapper, warmed up and at a fresh reset."""
    env = create_task_environment(
        task, assets, mode="teleoperation", device=device, num_envs=1, config_overrides=overrides,
        enable_self_collisions=False, enable_gripper_grasp_clamp=False, enable_grasp_ray_viz=grasp_ray_viz,
        seed=seed,
    )
    # Isaac Lab stores this Gym ID in the recording's env_args.
    env.cfg.env_name = task
    wrapper = TeleopManagerWrapper(env, output_dir=output_dir, output_filename=output_filename,
                                   demos_per_asset=1_000_000)
    wrapper.set_recording_assets(assets)
    warm_up_physics(env)
    stop_continuous_fabric_writes()
    return env, wrapper


def stop_continuous_fabric_writes():
    """Copy physics poses into Fabric once per rendered frame instead of after every physics step.

    The viewport (and the XR view mirrored from it) renders from Fabric. Kit's visualizer
    copies the PhysX poses into Fabric before each frame (``KitVisualizer.step``). Isaac Lab
    also leaves PhysX's own per-step Fabric writes on whenever it renders, which repeats that
    copy after each of the 25 physics steps of a control step. RTX camera sensors switch the
    writes on for themselves; with any, they stay on.
    """
    import carb.settings

    settings = carb.settings.get_settings()
    if not settings.get("/isaaclab/render/rtx_sensors"):
        settings.set("/physics/fabricUpdateTransformations", False)
