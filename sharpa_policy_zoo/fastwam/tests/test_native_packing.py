# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare adapted RGB packing and language formatting with the pinned native data function."""

import ast
import json
import numpy as np
import torch
from torchvision.transforms import Normalize
from torchvision.transforms import functional as F
from types import SimpleNamespace

from sharpa_policy_zoo.fastwam.config import upstream_root
from sharpa_policy_zoo.fastwam.data import compute_stats
from sharpa_policy_zoo.fastwam.spec import CAMERAS, DEFAULT_PROMPT
from sharpa_policy_zoo.fastwam.torch_data import D01Dataset


def test_native_video_actions_proprio_and_prompt_match(mobile_dataset_manifest, tmp_path):
    source = upstream_root() / "src/fastwam/datasets/lerobot/robot_video_dataset.py"
    tree = ast.parse(source.read_text())
    prompt = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "DEFAULT_PROMPT" for t in node.targets)
    )
    assert DEFAULT_PROMPT == ast.literal_eval(prompt.value)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RobotVideoDataset")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_get")
    method.decorator_list = []
    namespace = {"torch": torch, "transforms_F": F, "np": np, "DEFAULT_PROMPT": DEFAULT_PROMPT}
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    exec(compile(module, str(source), "exec"), namespace)
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps(compute_stats(mobile_dataset_manifest, track="mobile")))
    dataset = D01Dataset(mobile_dataset_manifest, "train", stats, text_mode="prompt", track="mobile")
    try:
        actual, numeric = dataset[0], dataset.numeric.window(0)
        episode = dataset.numeric.episodes[0]
        views = []
        for camera in CAMERAS:
            images = np.stack([episode.image(camera["key"], int(row)) for row in numeric["image_rows"]])
            tensor = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float() / 255
            views.append(F.resize(tensor, [240, 320], antialias=True))
        raw = {
            "pixel_values": torch.stack(views),
            "instruction": dataset.numeric.records[0]["instruction"],
            "action": torch.from_numpy(numeric["action"]),
            "proprio": torch.from_numpy(np.repeat(numeric["proprio"][:1], 33, axis=0)),
            "action_is_pad": torch.from_numpy(numeric["action_is_pad"]),
            "image_is_pad": torch.from_numpy(numeric["image_is_pad"]),
            "proprio_is_pad": torch.zeros(32, dtype=torch.bool),
        }

        class RawFixture:
            presample_images = True

            def __getitem__(self, index):
                return raw

        fixture = SimpleNamespace(
            max_padding_retry=0,
            skip_padding_as_possible=False,
            lerobot_dataset=RawFixture(),
            concat_multi_camera="robotwin",
            resize_transform=lambda x: x,
            crop_transform=lambda x: x,
            normalize_transform=Normalize(0.5, 0.5),
            override_instruction=None,
            use_text_embed_cache=False,
        )
        expected = namespace["_get"](fixture, 0)
        for key in ("video", "action", "proprio", "action_is_pad", "image_is_pad", "proprio_is_pad"):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        assert actual["video"].shape == (3, 9, 384, 320)
        assert actual["prompt"] == expected["prompt"]
        assert not torch.cuda.is_initialized()
    finally:
        dataset.close()
