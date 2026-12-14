"""The episode's domain-randomization draw: one nested mapping per episode.

    {"physics": {<entity>: {<property>: [float, ...]}},
     "visual":  {"lighting":   {"intensity": [x], "color_rgb": [r, g, b],
                                "hdri": path, "hdri_rotation_deg": [x]},
                 "materials":  {<asset>: [material path, ...]},
                 "properties": {<asset>: {"tint_rgb": [..], "roughness_offset": x, ...}},
                 "tint":       {<asset>: [r, g, b]}}}

Physics values are read back from PhysX right after the reset that starts the episode, so they
are the values the solver used for the whole trajectory:

    <object>/mass            [kg]
    <object>/friction        [static, dynamic]
    <arm>/finger_friction    [static, dynamic]

Visual values are what the appearance randomizer applied at that reset. A branch or key is
absent when nothing of its kind was randomized.

Storage:
    state HDF5   data/demo_N/dr_draw/physics/<entity>/<property>, float32, shape (1, k)
    LeRobot      meta/dr_draws.jsonl, one {"episode_index": i, "dr_draw": {...}} row per episode
"""

import json
from pathlib import Path

HDF5_KEY = "dr_draw"
LEROBOT_FILE = "meta/dr_draws.jsonl"


def from_recorded(tree) -> dict:
    """An episode's recorded ``dr_draw`` group (leaves of shape (1, k)) as JSON lists."""
    if isinstance(tree, dict):
        return {key: from_recorded(value) for key, value in tree.items()}
    return [float(x) for x in tree[0].tolist()]


def append_lerobot_row(root: Path, episode_index: int, draw: dict) -> None:
    """Record ``draw`` as the DR draw of LeRobot episode ``episode_index`` under ``root``."""
    path = Path(root) / LEROBOT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps({"episode_index": int(episode_index), "dr_draw": draw}) + "\n")


def read_lerobot_rows(root: Path) -> dict[int, dict]:
    """``{episode_index: draw}`` for a LeRobot dataset; empty when it records none."""
    path = Path(root) / LEROBOT_FILE
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["episode_index"]: row["dr_draw"] for row in rows}


def truncate_lerobot_rows(root: Path, episode_count: int) -> None:
    """Drop rows of episodes at or past ``episode_count``: a resumed export renders them again."""
    path = Path(root) / LEROBOT_FILE
    if not path.exists():
        return
    rows = read_lerobot_rows(root)
    path.write_text("".join(
        json.dumps({"episode_index": index, "dr_draw": draw}) + "\n"
        for index, draw in sorted(rows.items()) if index < episode_count
    ))
