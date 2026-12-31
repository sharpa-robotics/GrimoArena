# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.pop("PHOENIX_ALLOW_GPU", None)

import h5py
import json
import numpy as np
import torch

import pytest
from phoenix_d01.normalization import fit_normalization

from sharpa_policy_protocol.codec import encode_jpeg
from sharpa_policy_protocol.dataset import _PART_PATHS, DatasetManifest
from sharpa_policy_protocol.spec import D01, MOBILE

torch.set_num_threads(1)


def write_episode(root, session, rows=38, offset=0, recording_id=None):
    folder = root / session
    folder.mkdir(parents=True)
    meta = dict(finalized=True, success=True)
    if recording_id:
        meta["recording_id"] = recording_id
    (folder / "meta.json").write_text(json.dumps(meta))
    rng = np.random.default_rng(4)
    state = rng.normal(0, 0.05, (rows, 69)).astype(np.float32) + offset
    actions = state + np.arange(rows, dtype=np.float32)[:, None] * 0.01 + 0.2
    state[:, -3:] = [4, 5, 6]
    actions[:, -3:] = [0.4, -0.5, 0.6]
    state[:, 58] = actions[:, 58] = 0.5
    actions[0] = 999999
    with h5py.File(folder / "recording.hdf5", "w") as f:
        f.attrs["complete"] = 1
        f.attrs["metadata_json"] = json.dumps(
            dict(
                format="sharpa-sim-episode",
                state_parts={
                    group: dict(joint_names=list(D01.part(key).joint_names))
                    for key, (group, path) in _PART_PATHS.items()
                    if group is not None
                },
            )
        )
        for kind, values in [("state", state), ("action", actions)]:
            for key, (_, path) in _PART_PATHS.items():
                f[f"{kind}/{path}"] = MOBILE.split(values, D01)[key]
                f[f"validity/{kind}/{path}"] = np.ones(rows, bool)
        for stream, camera in zip(["binocular", "wrist_left", "wrist_right"], D01.cameras):
            color = [210, 20, 5] if stream == "binocular" else [5, 180, 20] if stream == "wrist_left" else [5, 20, 190]
            pixels = np.full((camera.height, camera.width, 3), color, np.uint8)
            if stream == "binocular":
                pixels = np.concatenate([pixels, np.full_like(pixels, [0, 0, 255])], axis=1)
            encoded = encode_jpeg(pixels)
            f[f"observation/cameras/{stream}/data"] = np.frombuffer(encoded * rows, np.uint8)
            f[f"observation/cameras/{stream}/len"] = np.arange(1, rows + 1) * len(encoded)
    return state, actions


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "data"
    states, actions = write_episode(root, "day/T01/train")
    write_episode(root, "day/T01/val", offset=20)
    manifest = DatasetManifest(root, "pick marker", ["day/T01/train"], ["day/T01/val"], {})
    path = tmp_path / "manifest.json"
    manifest.save(path)
    return dict(
        root=root, manifest=manifest, path=path, states=states, actions=actions, norm=fit_normalization(manifest)[0]
    )
