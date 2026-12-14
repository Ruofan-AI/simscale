"""Replay recorded states and actions, export observations and resume saved episodes."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from simscale.domain_randomization.draw import HDF5_KEY as DR_DRAW_KEY, append_lerobot_row, from_recorded


WARM_UP_STEPS = 40
WARM_UP_ENV_ARG = "warm_up_steps"


def warm_up_physics(env, steps=WARM_UP_STEPS, seed=None):
    """Step the new scene once so its first episode behaves like every later one.

    The first episode after scene creation does not reproduce: replaying an OpenArm pot
    episode first in a process diverged at step 973, the same replay second matched
    exactly, and an episode recorded first diverged from step 9 in every replay. A reset
    alone does not help; ``steps`` held control steps between two resets do (Phase 6).
    Run it before recording or replaying, with no recorder active. An open HDF5 recording
    notes the warm-up in its ``env_args`` so that replay can repeat it.

    Args:
        env: The task environment.
        steps: Control steps held between the two resets.
        seed: Seed for the first reset. Its randomized object poses shape the physics state
            the warm-up leaves behind, so an unseeded warm-up makes what follows irreproducible.
    """
    env.reset(warm_up=False, seed=seed)
    with torch.no_grad():
        for _ in range(steps):
            env.step(env.robot.measured_action())
    env.reset(warm_up=False)
    handler = getattr(getattr(env, "recorder_manager", None), "_dataset_file_handler", None)
    if handler is not None and handler._hdf5_file_stream is not None:
        handler.add_env_args({WARM_UP_ENV_ARG: steps})


def recorded_warm_up_steps(env_args: dict) -> int:
    """The warm-up steps the recording session ran before its first episode.

    Recordings that predate the ``env_args`` note: OpenArm sessions (Quest teleop) all warmed
    up ``WARM_UP_STEPS``; YAM sessions (leader teleop, the published datasets) never did.
    """
    if WARM_UP_ENV_ARG in env_args:
        return int(env_args[WARM_UP_ENV_ARG])
    return WARM_UP_STEPS if env_args.get("robot") not in (None, "yam") else 0


def disable_replay_hdf5_recording(env):
    """Leave LeRobot as the only recorder, including for Mimic environments.

    Mimic's HDF5 recorder ignores the manual recording flag when datagen_config
    exists. Retaining it would buffer a second copy of every RGB frame.
    """
    from isaaclab.managers import RecorderManager

    recorder_cfg = getattr(env.recorder_manager, "cfg", None)
    if recorder_cfg is None:
        # RecorderManager(None, env) returns before creating its cfg member.
        env.cfg.recorders = None
        return
    recorder_cfg.export_in_close = False
    env.recorder_manager.close()
    env.cfg.recorders = None
    env.recorder_manager = RecorderManager(None, env)


def restore_state_keeping_targets(scene, state, env_ids):
    """Restore a recorded state, keeping the joint targets the previous action set.

    ``InteractiveScene.reset_to`` also sets each position target to the restored
    position. Live, the subtask signals run before the next action and see the
    previous action's targets. Grasp detection compares the jaw's target with its
    position to find a jaw held open by the object (``grasp.blocked_jaw_m``).
    """
    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=scene.device)
    commands = {name: articulation.actuators.target_command for name, articulation in scene.articulations.items()}
    targets = {
        name: (command.position.torch[env_ids].clone(), command.velocity.torch[env_ids].clone())
        for name, command in commands.items()
    }
    scene.reset_to(state, env_ids, is_relative=False)
    for name, (position, velocity) in targets.items():
        commands[name].set_position_index(value=position, env_ids=env_ids)
        commands[name].set_velocity_index(value=velocity, env_ids=env_ids)


def restore_action_initial_state(scene, state, env_ids):
    """Restore the complete physical state before an action-only rollout.

    A pose-only restore retains velocities from reset/settling, which gives
    objects an unintended impulse on the next physics step. Measured joint
    velocities belong in the physical state, not in the velocity targets of
    the position controller.
    """
    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=scene.device)
    scene.reset_to(state, env_ids, is_relative=False)
    for name, articulation in scene.articulations.items():
        if name in state.get("articulation", {}):
            articulation.actuators.target_command.set_velocity_index(
                value=torch.zeros_like(state["articulation"][name]["joint_velocity"]),
                env_ids=env_ids,
            )
    scene.write_data_to_sim()


class ReplayTimeline:
    """Align a source episode's simulator states with its policy actions.

    Isaac Lab normally records a post-step state. Some collection tools store
    pre-step states, sometimes including one extra terminal state. The saved
    policy joint observations distinguish these formats even at equal lengths.
    Timing is resolved per episode because one HDF5 can contain both layouts.

    Args:
        episode: Recorded episode.
        robot: The replay env's runtime robot (``env.robot``); its arms locate each
            manipulator's joints in the recorded articulation states by name.
    """

    def __init__(self, episode, robot):
        self.episode = episode
        self.states_before_actions = False
        obs = episode.data.get("obs", {})
        articulations = episode.data.get("states", {}).get("articulation", {})
        count = len(episode.data["actions"])
        if not count:
            return
        same_index = []
        previous_index = []
        includes_terminal = False
        for arm in robot.arms.values():
            joints = obs.get(f"{arm.name}_joint_pos")
            states = articulations.get(arm.manipulator.articulation, {}).get("joint_position")
            if joints is None or states is None or joints.ndim != 2 or states.ndim != 2:
                continue
            if len(joints) != count or len(states) < count or states.shape[1] <= max(arm.arm_joint_ids):
                continue
            positions = states[:, arm.arm_joint_ids]
            same_index.append(torch.equal(joints, positions[:count]))
            previous_index.append(torch.equal(joints[1:], positions[:count - 1]))
            includes_terminal |= len(states) == count + 1
        self.states_before_actions = bool(same_index) and all(same_index) and (includes_terminal or not all(previous_index))

    def before_action(self, index):
        """Return the complete simulator state before action index."""
        if not self.states_before_actions and index == 0:
            state = self.episode.get_initial_state()
        else:
            state = self.episode.get_state(index if self.states_before_actions else index - 1)
        if state is None:
            raise ValueError(f"Missing recorded state before action {index}")
        return state

    def after_action(self, index):
        """Return the expected result state, or None for an unsaved terminal state."""
        return self.episode.get_state(index + int(self.states_before_actions))

    def steps(self, mode="state"):
        """Yield the initial or per-frame restore and every source action in order."""
        if mode not in ("state", "action"):
            raise ValueError(f"Unknown replay mode: {mode}")
        for index, action in enumerate(self.episode.data["actions"]):
            state = self.before_action(index) if index == 0 or mode == "state" else None
            yield state, action


def proprioception_terms(layout) -> tuple[str, ...]:
    """Observation terms that make up ``observation.state``, in action-layout order."""
    return tuple(term for m in layout.manipulators
                 for term in (f"{m.name}_joint_pos", f"{m.side}_gripper_state"))


def recorded_observations(spec, observations, episodes, slots, step):
    """Pair fresh images with source proprioception where it was recorded.

    Preserve the live simulator buffer and use its observations for missing
    terms. Batched replay may have inactive slots as shorter episodes finish.
    """
    policy = observations["policy"].copy()
    for key in proprioception_terms(spec.action_layout):
        if key not in policy:
            continue
        values = policy[key].clone()
        for slot in slots:
            saved = episodes[slot].data.get("obs", {}).get(key)
            if saved is not None:
                values[slot] = saved[step].reshape_as(values[slot]).to(values)
        policy[key] = values
    return {**observations, "policy": policy}


def refresh_replay_observations(env, cameras, env_ids, num_renders=1):
    """Refresh cached observations after a state teleport, without physics.

    Reset only camera caches: refreshing all sensors here would discard the
    contact forces needed by grasp detection. Rendering alone does not invalidate
    camera tensors, and sim.forward() alone does not render or update obs_buf.
    """
    env.sim.forward()
    for camera in cameras:
        camera.reset(env_ids)
    if cameras:
        for _ in range(num_renders):
            env.sim.render()
        for camera in cameras:
            camera.update(0.0, force_recompute=True)
    env.obs_buf = env.observation_manager.compute(update_history=False)


def stack_replay_states(states: Sequence[dict], device: str) -> dict:
    """Combine single-episode states along the environment dimension.

    Args:
        states (Sequence[dict]): Nonempty, identically structured simulator states;
            tensor leaves must have a leading singleton environment dimension.
        device (str): Device receiving the combined state tensors.

    Returns:
        dict: Combined state with one leading row per input episode.
    """
    if not states:
        raise ValueError("Cannot combine an empty replay state batch")

    def combine(values, path):
        first = values[0]
        if isinstance(first, dict):
            if any(not isinstance(value, dict) or value.keys() != first.keys() for value in values):
                raise ValueError(f"Replay state structures differ at {path}")
            return {key: combine([value[key] for value in values], f"{path}/{key}") for key in first}
        if any(not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[0] != 1
               or value.shape[1:] != first.shape[1:] for value in values):
            raise ValueError(f"Replay state leaves must have compatible singleton rows at {path}")
        return torch.cat(values, dim=0).to(device)

    return combine(states, "state")


def episode_dr_draw(env: Any, episode: Any, slot: int) -> dict:
    """An exported episode's DR draw (see :mod:`simscale.domain_randomization.draw`).

    The physics branch comes from the source episode's recording; the visual branch is the
    look this export's reset drew for ``slot``. Empty when neither was randomized.
    """
    draw = from_recorded(episode.data.get(DR_DRAW_KEY) or {})
    manager = getattr(env, "_domain_rand_manager", None)
    if manager is not None and manager.is_enabled:
        draw["visual"] = manager.last_draw.get(slot, {})
    return draw


def replay_state_batches(
    env: Any,
    simulation_app: Any,
    dataset: Any,
    episode_names: Sequence[str],
    episode_ids: Sequence[int],
    cameras: Sequence[Any],
    restore_scene: Callable,
    *,
    seed: int = 0,
    max_steps: int | None = None,
    max_pending_images: int = 240,
    max_pending_video_encodes: int = 1,
    manifest_path: Path,
) -> int:
    """Render independent episodes together without advancing physics.

    Episodes run in fixed batches, with each slot omitted from recording when
    its episode ends. Saves follow input order, including a partial final batch.
    Source states remain on CPU until their current frame is needed. Appearance
    resets happen once per batch; a shared dome light is common to every slot.

    Args:
        env (Any): Replay environment; ``num_envs`` determines batch capacity.
        simulation_app (Any): Isaac application providing shutdown status.
        dataset (Any): Open HDF5 handler exposing ``load_episode``.
        episode_names (Sequence[str]): HDF5 episode names indexed by episode ID.
        episode_ids (Sequence[int]): Requested input episode order.
        cameras (Sequence[Any]): Camera sensors refreshed after state restoration.
        restore_scene (Callable): Pose-restoration function accepting ``is_relative``.
        seed (int): Base appearance-reset seed, offset by each batch's first input ID.
        max_steps (int | None): Optional per-episode frame limit for short replay tests.
        max_pending_images (int): Shared PNG-writer queue threshold.
        max_pending_video_encodes (int): Pending episode-encoding limit.
        manifest_path (Path): JSONL mapping saved episodes to source IDs and frame counts.

    Returns:
        int: Number of saved episodes.
    """
    recorder = env.lerobot_recorder
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    saved = 0
    with torch.inference_mode(), manifest_path.open("a" if recorder.episode_count else "w") as manifest:
        for begin in range(0, len(episode_ids), env.num_envs):
            selected = list(episode_ids[begin:begin + env.num_envs])
            episodes = [dataset.load_episode(episode_names[index], "cpu") for index in selected]
            if any(episode is None for episode in episodes):
                raise ValueError("A requested replay episode could not be loaded")
            lengths = [len(episode.data["actions"]) for episode in episodes]
            if max_steps is not None:
                lengths = [min(count, max_steps) for count in lengths]
            discard = recorder._discard_first_n_frames + recorder._discard_last_n_frames
            if any(count <= discard for count in lengths):
                raise ValueError("Every replay episode must retain frames after trimming")
            timelines = [ReplayTimeline(episode, env.robot) for episode in episodes]

            env.reset(seed=seed + selected[0], warm_up=False)
            recorder._recording_active = False
            env._recording_active = False
            slots = list(range(len(episodes)))
            recorder.start_streamed_replay_batch(slots)
            actions = torch.zeros((env.num_envs, episodes[0].data["actions"].shape[-1]), device=env.device)
            print(f"[INFO] Replay batch source IDs {selected}, lengths {lengths}", flush=True)

            for step in range(max(lengths)):
                if not simulation_app.is_running():
                    raise RuntimeError("Replay interrupted before all episodes were saved")
                active = [slot for slot, count in enumerate(lengths) if step < count]
                env_ids = torch.tensor(active, device=env.device, dtype=torch.long)
                states = [timelines[slot].before_action(step) for slot in active]
                state = stack_replay_states(states, env.device)
                restore_scene(env.scene, state, env_ids, is_relative=True)
                refresh_replay_observations(env, cameras, env_ids, num_renders=4 if step == 0 else 1)
                actions[env_ids] = torch.stack([episodes[slot].get_action(step) for slot in active]).to(env.device)
                frame = recorded_observations(env.robot.spec, env.obs_buf, episodes, active, step)
                recorder.record_frame(frame, actions, env_ids=active)
                # Bound aggregate RGB memory independently of replay batch size.
                if (step + 1) % max(1, 30 // len(slots)) == 0:
                    recorder.flush_replay_frames(wait_for_images=False, max_pending_images=max_pending_images)
                if (step + 1) % 100 == 0:
                    print(f"[INFO] Replay batch {begin // env.num_envs + 1}: step {step + 1}/{max(lengths)}", flush=True)

            for slot, source_id in enumerate(selected):
                output_id = recorder.episode_count
                recorder.save_streamed_replay_episode(max_pending_video_encodes, env_id=slot)
                manifest.write(json.dumps(dict(
                    episode_index=output_id, source_episode_id=source_id,
                    source_episode_name=episode_names[source_id], env_id=slot,
                    rendered_frames=lengths[slot], retained_frames=lengths[slot] - discard,
                )) + "\n")
                manifest.flush()
                draw = episode_dr_draw(env, episodes[slot], slot)
                if draw:
                    append_lerobot_row(manifest_path.parents[1], output_id, draw)
                saved += 1
    return saved


def validate_replay_prefix(spec, root: Path, dataset, names: list[str], ids: list[int],
                           count: int, first: int, last: int, max_steps: int | None = None) -> None:
    """Validate existing actions and repair a missing final source-manifest row.

    Args:
        spec (RobotSpec): The replay robot; its action layout orders ``observation.state``.
        root (Path): Existing LeRobot dataset directory.
        dataset: Open IsaacLab HDF5 handler exposing ``load_episode``.
        names (list[str]): Source episode names in HDF5 order.
        ids (list[int]): Full requested source episode order, including saved episodes.
        count (int): Number of episodes committed to LeRobot metadata.
        first (int): Number of leading frames discarded during recording.
        last (int): Number of trailing frames discarded during recording.
        max_steps (int | None): Optional original replay frame cap.
    """
    import numpy as np
    import pyarrow.parquet as pq

    if count > len(ids):
        raise ValueError("Existing replay has more episodes than the requested source selection")
    manifest = root / "meta/replay_sources.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()] if manifest.exists() else []
    if len(rows) not in (count, max(0, count - 1)):
        raise ValueError("Replay source manifest does not match the committed episode prefix")
    info = json.loads((root / "meta/info.json").read_text())
    terms = proprioception_terms(spec.action_layout)
    for output_id, source_id in enumerate(ids[:count]):
        episode = dataset.load_episode(names[source_id], "cpu")
        actions = episode.data["actions"].cpu().numpy()
        length = min(len(actions), max_steps) if max_steps is not None else len(actions)
        expected = actions[first:length - last if last else length]
        path = root / info["data_path"].format(episode_index=output_id,
                                              episode_chunk=output_id // info["chunks_size"])
        observations = episode.data.get("obs", {})
        has_proprio = all(key in observations for key in terms)
        columns = ["action", "observation.state"] if has_proprio else ["action"]
        table = pq.read_table(path, columns=columns)
        actual = np.asarray(table["action"].to_pylist())
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError(f"Existing replay episode {output_id} does not match source {source_id}")
        if has_proprio:
            saved_state = np.asarray(table["observation.state"].to_pylist())
            expected_state = np.concatenate([
                observations[key].reshape(len(actions), -1).cpu().numpy()
                for key in terms
            ], axis=1)[first:length - last if last else length]
            if not np.array_equal(saved_state, expected_state):
                raise ValueError(f"Existing replay episode {output_id} has different source proprioception")
        if output_id < len(rows):
            row = rows[output_id]
            if (row["episode_index"], row["source_episode_id"], row["source_episode_name"],
                    row["retained_frames"]) != (output_id, source_id, names[source_id], len(expected)):
                raise ValueError(f"Replay source manifest mismatch at episode {output_id}")
        else:
            rows.append(dict(episode_index=output_id, source_episode_id=source_id,
                             source_episode_name=names[source_id], rendered_frames=length,
                             retained_frames=len(expected), recovered_after_save=True))
    if rows:
        temporary = manifest.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
        temporary.replace(manifest)
