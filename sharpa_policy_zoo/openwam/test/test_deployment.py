# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test exported D01 inference in a fresh offline process using only a current observation."""

import argparse
import json
import numpy as np
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from sharpa_policy_protocol.frames import make_obs_frame
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.openwam.contract import policy_interface


def write_observation(episode, row, output, track="mobile"):
    from sharpa_policy_protocol.dataset import EpisodeReader

    prompt = json.loads((episode.parent / "meta.json").read_text())["task"]["name"]
    interface = policy_interface(track)
    reader = EpisodeReader(episode, interface=interface)
    try:
        images = {k: reader.image(k, row) for k in interface.camera_keys}
        np.savez(output, **images, state=reader.states[row], instruction=np.array(prompt))
    finally:
        reader.close()


def offline_check(final_dir, obs_path):
    # Validate the actual standalone deploy path. The child does not receive an episode,
    # manifest, cache path or source checkpoint. HF/network lookup is disabled by its parent.
    from sharpa_policy_zoo.openwam.policy_model import D01InferencePolicy

    interface = policy_interface(json.loads((final_dir / "d01_config.json").read_text())["track"])

    with np.load(obs_path, allow_pickle=False) as obs:
        frame = make_obs_frame(
            0,
            str(obs["instruction"].item()),
            {k: obs[k] for k in interface.camera_keys},
            interface.split(obs["state"], D01),
        )
    from transformers import AutoTokenizer

    from safetensors import torch as safe_torch

    root = final_dir.resolve()
    loaded_weights, loaded_tokenizers = [], []
    original_load = safe_torch.load_file
    original_tokenizer = AutoTokenizer.from_pretrained

    def checked_path(path):
        result = Path(path).resolve()
        if not result.is_relative_to(root):
            raise AssertionError(f"External deployment asset: {result}")
        return result

    def check_weights(path, *args, **kwargs):
        loaded_weights.append(checked_path(path))
        return original_load(path, *args, **kwargs)

    def check_tokenizer(path, *args, **kwargs):
        loaded_tokenizers.append(checked_path(path))
        return original_tokenizer(path, *args, **kwargs)

    def check_file(event, args):
        if event == "open" and isinstance(args[0], str):
            p = Path(args[0])
            if p.name in {"index.json", "contract.json", "manifest.json", "normalization.json", "COMPLETE.json"}:
                checked_path(p)
            if p.suffix in {".safetensors", ".h5", ".hdf5"}:
                checked_path(p)

    sys.addaudithook(check_file)
    with (
        patch.object(safe_torch, "load_file", side_effect=check_weights),
        patch.object(AutoTokenizer, "from_pretrained", side_effect=check_tokenizer),
        patch("h5py.File", side_effect=AssertionError("H5 access during inference")),
    ):
        policy = D01InferencePolicy(final_dir)
        assert len(loaded_weights) == 1 and loaded_tokenizers
        generated = []
        real_generate = policy.model.generate

        def capture(*args, **kwargs):
            result = real_generate(*args, **kwargs)
            generated.append(result["actions"].copy())
            return result

        with patch.object(policy.model, "generate", side_effect=capture):
            actions = policy.predict(frame)
    assert actions.shape == (32, interface.dim(D01)) and actions.dtype == np.float32 and np.isfinite(actions).all()
    stats = json.loads((final_dir / "normalization.json").read_text())
    lo = np.asarray(stats["action"]["minimum"], dtype=np.float32)
    hi = np.asarray(stats["action"]["maximum"], dtype=np.float32)
    (normalized,) = generated
    np.testing.assert_allclose(actions, (hi - lo) * (normalized + 1.0) / 2.0 + lo, rtol=1e-6, atol=1e-6)
    outside = int(((actions > hi) | (actions < lo)).sum())
    print(f"Train-range diagnostic: {outside}/{actions.size} predictions outside recorded joint ranges", flush=True)
    np.testing.assert_array_equal(actions[:, lo == hi], np.broadcast_to(lo[lo == hi], (32, (lo == hi).sum())))
    print(
        f"PASS independent D01 final: 3 RGB, current state ({interface.dim(D01)},), one prompt; "
        f"{policy.spec['denoise_steps']} denoise steps -> {actions.shape} finite absolute commands ({interface.track})",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--episode", type=Path)
    group.add_argument("--observation", type=Path)
    parser.add_argument("--row", type=int, default=0)
    args = parser.parse_args()
    if args.observation:
        offline_check(args.final_dir, args.observation)
    else:
        with tempfile.TemporaryDirectory(prefix="openwam_online_") as tmp:
            obs = Path(tmp) / "observation.npz"
            track = json.loads((args.final_dir / "d01_config.json").read_text())["track"]
            write_observation(args.episode, args.row, obs, track)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HOME=tmp)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sharpa_policy_zoo.openwam.test.test_deployment",
                    "--final-dir",
                    str(args.final_dir.resolve()),
                    "--observation",
                    str(obs),
                ],
                env=env,
                check=True,
            )
