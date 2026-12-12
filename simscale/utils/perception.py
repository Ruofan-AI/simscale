"""Observation extraction (masks, joint/gripper state) and camera/calibration utilities."""
from ast import literal_eval
from typing import Dict, List

import torch

from isaaclab.managers import SceneEntityCfg

def extract_background_mask(env, sensor_cfg):
    """Return ground and sky pixels for each environment as a boolean (N, H, W) tensor.

    Ground labels come from the current sensor's semantic annotation. Infinite
    image-plane depth identifies pixels beyond the scene geometry.
    """
    camera = env.scene[sensor_cfg.name]
    outputs = camera.data.output
    mask = torch.isinf(outputs["distance_to_image_plane"].torch[..., 0])
    segmentation_info = (camera.data.info or {}).get("semantic_segmentation") or {}
    labels = segmentation_info.get("idToLabels", {})
    segmentation = outputs["semantic_segmentation"].torch
    for label_id, attributes in labels.items():
        if attributes.get("class") != "ground":
            continue
        if isinstance(label_id, str) and label_id.startswith("("):
            # Replicator can supply an RGBA key or its packed 32-bit pixel value.
            rgba = literal_eval(label_id)
            if segmentation.shape[-1] == 4:
                color = segmentation.new_tensor(rgba)
                mask |= (segmentation == color).all(dim=-1)
            else:
                packed = int.from_bytes(bytes(rgba), "little", signed=True)
                mask |= segmentation[..., 0] == packed
        else:
            mask |= segmentation[..., 0] == int(label_id)
    return mask


def joint_positions(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the positions of the joints ``asset_cfg`` names, in its resolved order.

    Proprioception terms name a manipulator's arm joints (with ``preserve_order``) or its
    gripper command joint, so the result never depends on the articulation's joint order.

    Returns:
        torch.Tensor: float, shape (num_envs, len(asset_cfg.joint_ids)).
    """
    asset = env.scene[asset_cfg.name]
    return asset.data.joint_pos.torch[:, asset_cfg.joint_ids]


# ===========================================================================
# Camera calibration and viewport utilities
# ===========================================================================


def intrinsics_to_matrix(intrinsics: Dict[str, float]) -> List[float]:
    """Convert a camera intrinsics dict to a flat, row-major 3x3 matrix.

    Args:
        intrinsics (dict): Pinhole intrinsics with keys ``fx``, ``fy``, ``cx``, ``cy``.

    Returns:
        list[float]: The 9 entries of the row-major intrinsic matrix
            ``[fx, 0, cx, 0, fy, cy, 0, 0, 1]``.
    """
    return [
        intrinsics["fx"], 0.0, intrinsics["cx"],
        0.0, intrinsics["fy"], intrinsics["cy"],
        0.0, 0.0, 1.0
    ]

def setup_real_camera_viewports_from_scene(scene):
    """Create viewport windows bound to the scene's top and wrist cameras.

    Each camera's prim path is its sensor's path in env 0. A camera the robot does not have
    (OpenArm has only ``top``) gets no window.

    Args:
        scene (InteractiveScene): Scene whose ``<name>_camera`` sensors the robot config created.

    Returns:
        tuple: ``(top_viewport, left_wrist_viewport, right_wrist_viewport)`` viewport windows;
            each entry is None if the scene has no such camera.
    """
    viewports = []
    for name in ("top", "left_wrist", "right_wrist"):
        camera = scene.sensors.get(f"{name}_camera")
        if camera is None:
            viewports.append(None)
            continue
        prim_path = camera.cfg.prim_path.replace(scene.env_regex_ns, scene.env_prim_paths[0])
        title = name.replace("_", " ").title()
        viewports.append(_setup_camera_viewport(
            prim_path, f"{title} Camera (Real)", (480, 360), position_type=name))
    return tuple(viewports)


def _setup_camera_viewport(cam_prim_path, window_title, size, position_type="top"):
    """Create a viewport window, bind it to a camera prim, and dock it in a corner.

    Args:
        cam_prim_path (str): USD prim path of the camera to bind to the viewport.
        window_title (str): Title of the viewport window.
        size (tuple): ``(width, height)`` of the window in pixels.
        position_type (str): Docking position: ``"top"``,
            ``"left_wrist"``, or ``"right_wrist"``.

    Returns:
        ViewportWindow: The created viewport window.
    """
    import omni.kit.app
    import omni.ui as ui
    from omni.kit.viewport.window import ViewportWindow

    app = omni.kit.app.get_app()
    window_width, window_height = size

    # 1) Create the window
    vp_window = ViewportWindow(window_title, width=window_width, height=window_height, visible=True)

    # 2) Let the UI realize the viewport API
    # Without this, get_viewport_from_window_name(window_title) may be None
    for _ in range(10):
        app.update()

    # 3) Get the specific viewport API for this window (not the active one)
    vp_api = vp_window.viewport_api

    # 4) Bind the camera to this window.
    # Use the window API so it creates/attaches a render product for you.
    try:
        vp_api.set_active_camera(cam_prim_path)
        vp_api.set_texture_resolution((window_width, window_height))

    except Exception as exc:
        print(f"[WARNING] Failed to bind camera '{cam_prim_path}' to '{window_title}': {exc}")

    # 5) Docking/positioning
    try:
        main_window = ui.Workspace.get_window("Viewport")
        dock_win = ui.Workspace.get_window(window_title)
        if main_window and dock_win:
            margin = 10
            if position_type == "top":
                # Top-right corner of main viewport
                dock_win.position_x = main_window.position_x + max(0, main_window.width - window_width - margin)
                dock_win.position_y = main_window.position_y + margin
            elif position_type == "left_wrist":
                # Bottom-left area (under left arm in the scene)
                dock_win.position_x = main_window.position_x + margin
                dock_win.position_y = main_window.position_y + max(0, main_window.height - window_height - margin)
            elif position_type == "right_wrist":
                # Bottom-right area (under right arm in the scene)
                dock_win.position_x = main_window.position_x + max(0, main_window.width - window_width - margin)
                dock_win.position_y = main_window.position_y + max(0, main_window.height - window_height - margin)
    except Exception:
        pass

    print(f"[INFO] Camera viewport '{window_title}' bound to {cam_prim_path} at {window_width}x{window_height}")
    return vp_window
