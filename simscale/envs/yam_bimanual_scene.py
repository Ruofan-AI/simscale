"""Scene configuration for the bimanual workstation (table, lighting, cameras, the robot)."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxCollisionCfg

from simscale.configs import get_task_config, resolve_workstation_usd_path
from simscale.objects.physics import existing_physics
from simscale.rendering import get_camera_settings
from simscale.robot.registry import build_articulations
from simscale.utils.perception import intrinsics_to_matrix


@configclass
class YamBimanualSceneCfg(InteractiveSceneCfg):
    """IsaacLab scene configuration for the bimanual workstation.

    Contains ground plane, dome light and workstation mesh. :meth:`build_from_spec` adds
    the selected robot's articulations and one tiled camera per robot camera entry.

    Each camera renders one tiled batch across the parallel environments. For example,
    ``scene["top_camera"].data.output["rgb"]`` contains uint8 images with shape
    ``(num_envs, height, width, 3)``.
    """

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(semantic_tags=[("class", "ground")]))

    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=800.0, color=(0.75, 0.75, 0.75))
    )

    # Workstation geometry (table + walls) - immovable kinematic collider.
    # Uses AssetBaseCfg so it is not managed as a RigidObject at runtime.
    workstation = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Workstation",
        spawn=sim_utils.UsdFileCfg(
            # Global YAML default; make_task_env applies the task/mode override.
            usd_path=resolve_workstation_usd_path(
                get_task_config(None)["workstation"]["asset"]
            ),
            rigid_props=existing_physics(UsdPhysicsRigidBodyCfg(kinematic_enabled=True)),
            collision_props=existing_physics(PhysxCollisionCfg()),
        ),
    )

    def build_from_spec(self, spec, *, renderer_cfg=None):
        """Add the robot's articulations and cameras from a :class:`RobotSpec`.

        Everything scene-side that derives from the robot is read from ``spec`` here:
        articulations (drives, gravity, base poses) and camera intrinsics/poses. The scene
        has no robot until this runs; ``make_task_env`` calls it once with the task's spec.
        Contact sensors are added separately by ``configure_contact_sensors``.

        Args:
            spec (RobotSpec): The robot spec (defaults or task-overridden) to build from.
            renderer_cfg: Renderer configuration shared by the camera views.
                Each sensor receives its own copy. Defaults to the session settings.
        """
        for name, articulation_cfg in build_articulations(spec).items():
            setattr(self, name, articulation_cfg)
            print(f"[INFO] {spec.name} articulation {name}: pos={articulation_cfg.init_state.pos}, "
                  f"quat(xyzw)={articulation_cfg.init_state.rot}")

        # Camera intrinsics were calibrated at this (width, height); the pinhole spawn cfg
        # uses it to convert intrinsics to focal length/aperture, decoupled from render res.
        calib_width, calib_height = spec.intrinsic_resolution

        # The task factory applies per-task and CLI overrides after scene construction.
        rendering = get_task_config(None)["rendering"]
        if renderer_cfg is None:
            renderer_cfg = get_camera_settings().make_renderer_cfg()

        # One Camera per camera in the robot config (spec.camera_names). Each camera's
        # mount is its prim_path (a world prim, or under an arm link so it follows the arm);
        # adding a camera is a config entry, not code. Scene attribute = "<name>_camera".
        for name in spec.camera_names:
            setattr(self, f"{name}_camera", CameraCfg(
                prim_path=spec.camera_prim_path(name),
                update_period=0.0,
                height=rendering["render_height"],
                width=rendering["render_width"],
                data_types=["rgb"],
                renderer_cfg=renderer_cfg.copy(),
                spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                    intrinsic_matrix=intrinsics_to_matrix(spec.camera_intrinsics(name)),
                    width=calib_width,
                    height=calib_height,
                    f_stop=0.0,
                    projection_type="pinhole",
                    lock_camera=False,
                ),
                offset=CameraCfg.OffsetCfg(
                    pos=spec.camera_position(name),
                    rot=spec.camera_quaternion_opengl(name),
                    convention="opengl",
                ),
            ))
