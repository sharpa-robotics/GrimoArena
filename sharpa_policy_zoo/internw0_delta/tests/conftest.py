# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic D01 sessions and a prepared run for CPU tests; no weights, GPU or network."""

import h5py
import hashlib
import io
import json
import numpy as np
import os
import sys
import torch
from pathlib import Path

import pytest
from PIL import Image

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_protocol.spec import CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST, D01, MOBILE

UPSTREAM = Path(os.environ.get("SHARPA_POLICY_UPSTREAM", Path(__file__).resolve().parents[1] / ".upstream")).resolve()
if not (UPSTREAM / "src" / "wam").is_dir():
    pytest.skip(f"InternW0-Delta checkout not found at {UPSTREAM}", allow_module_level=True)
for _path in (UPSTREAM / "src", UPSTREAM):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

GROUPS = {
    "left_arm_joint_state": ("left_arm", "left_arm/joint/position"),
    "left_ee_joint_state": ("left_hand", "left_hand/joint/position"),
    "right_arm_joint_state": ("right_arm", "right_arm/joint/position"),
    "right_ee_joint_state": ("right_hand", "right_hand/joint/position"),
    "torso_joint_state": ("torso", "torso/position"),
}
STREAMS = {CAM_HEAD: "binocular", CAM_LEFT_WRIST: "wrist_left", CAM_RIGHT_WRIST: "wrist_right"}
CAMERA_CHANNEL = {CAM_HEAD: 0, CAM_LEFT_WRIST: 1, CAM_RIGHT_WRIST: 2}


def row_color(row: int) -> int:
    """Pixel intensity that identifies a row in a decoded image."""
    return 20 + 4 * row


def write_episode(folder: Path, rows: int, seed: int, instruction: str) -> tuple[np.ndarray, np.ndarray]:
    """Write a complete sharpa-sim-episode session; returns (states, actions) in mobile69 order."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    dim = MOBILE.dim(D01)
    states = np.cumsum(rng.normal(0, 0.01, (rows, dim)), axis=0).astype(np.float32) + rng.normal(0, 0.3, dim)
    actions = (states + rng.normal(0, 0.02, (rows, dim))).astype(np.float32)
    states = states.astype(np.float32)
    meta = {"finalized": True, "status": "complete", "success": True, "task": {"id": "T01"}}
    (folder / "meta.json").write_text(json.dumps(meta))
    path = folder / f"{folder.name}.h5"
    with h5py.File(path, "w") as f:
        f.attrs["complete"] = 1
        f.attrs["metadata_json"] = json.dumps({
            "format": "sharpa-sim-episode",
            "state_parts": {
                group: {"joint_names": list(D01.part(key).joint_names)} for key, (group, _) in GROUPS.items()
            },
        })
        parts = MOBILE.split(states, D01), MOBILE.split(actions, D01)
        for key, (_, dataset) in [*GROUPS.items(), ("base_velocity", (None, "chassis/vel"))]:
            for kind, values in zip(("state", "action"), parts):
                f.create_dataset(f"{kind}/{dataset}", data=values[key])
                f.create_dataset(f"validity/{kind}/{dataset}", data=np.ones_like(values[key], np.uint8))
        for camera, stream in STREAMS.items():
            spec = D01.camera(camera)
            chunks = []
            for row in range(rows):
                width = spec.width * (2 if camera == CAM_HEAD else 1)
                image = np.full((spec.height, width, 3), 30, np.uint8)
                image[:, : spec.width, CAMERA_CHANNEL[camera]] = row_color(row)
                if camera == CAM_HEAD:
                    image[:, spec.width :] = 250  # right eye, never used
                data = io.BytesIO()
                Image.fromarray(image).save(data, format="JPEG", quality=95)
                chunks.append(data.getvalue())
            group = f.require_group(f"observation/cameras/{stream}")
            group.create_dataset("data", data=np.frombuffer(b"".join(chunks), np.uint8))
            group.create_dataset("len", data=np.cumsum([len(c) for c in chunks]))
    return states, actions


@pytest.fixture(scope="session", autouse=True)
def upstream_work_dir(tmp_path_factory):
    """Upstream copies statistics into its work directory (``./runs/`` unless a run registers one)."""
    from wam.utils import misc

    misc.register_work_dir(str(tmp_path_factory.mktemp("upstream_work_dir")))


@pytest.fixture(scope="session")
def d01_run(tmp_path_factory):
    """Three sessions (two train, one val), a manifest, source identity, statistics, Hydra configs, text cache."""
    from wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    from sharpa_policy_zoo.internw0_delta.prepare import prepared_paths
    from sharpa_policy_zoo.internw0_delta.recipe import write_hydra_configs
    from sharpa_policy_zoo.internw0_delta.source import write_source_identity
    from sharpa_policy_zoo.internw0_delta.stats import write_statistics

    tmp = tmp_path_factory.mktemp("d01")
    root = tmp / "data"
    episodes = {}
    for name, rows, seed in (("s_a", 46, 1), ("s_b", 40, 2), ("s_c", 38, 3)):
        episodes[name] = write_episode(root / name, rows, seed, "pick")
    manifest = DatasetManifest(
        root=root,
        instruction="pick up the cube",
        train=["s_a", "s_b"],
        val=["s_c"],
        instructions={"s_b": "place the cube"},
    )
    manifest_path = tmp / "manifest.json"
    manifest.save(manifest_path)
    paths = prepared_paths(tmp / "prepared")
    write_source_identity(paths["source"], manifest_path, None, "mobile", "arm_hand_delta_torso_base_absolute")
    write_statistics(paths["source"], paths["stats"])
    write_hydra_configs(
        paths["hydra"],
        track="mobile",
        source_dir=paths["source"],
        stats_path=paths["stats"],
        text_cache_dir=paths["text_cache"],
    )
    paths["text_cache"].mkdir(parents=True)
    for task in ("pick up the cube", "place the cube"):
        prompt = DEFAULT_PROMPT.format(task=task)
        name = f"{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan22ti2v5b.pt"
        torch.save(
            {"context": torch.zeros(128, 8, dtype=torch.bfloat16), "mask": torch.ones(128, dtype=torch.bool)},
            paths["text_cache"] / name,
        )
    return dict(tmp=tmp, manifest=manifest, manifest_path=manifest_path, episodes=episodes, **paths)


@pytest.fixture(scope="session")
def data_cfg(d01_run):
    import yaml

    return yaml.safe_load((d01_run["hydra"] / "data" / "d01.yaml").read_text())


@pytest.fixture(scope="session")
def train_dataset(data_cfg):
    """Training dataset with the color jitter switched off, so pixel checks are exact; jitter has its own tests."""
    from hydra.utils import instantiate

    return instantiate({**data_cfg["train"], "image_color_jitter": None})


@pytest.fixture(scope="session")
def jittered_train_dataset(data_cfg):
    """Training dataset exactly as configured, with the upstream RoboDojo color jitter."""
    from hydra.utils import instantiate

    return instantiate(data_cfg["train"])
