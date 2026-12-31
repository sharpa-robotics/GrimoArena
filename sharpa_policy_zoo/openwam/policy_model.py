# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a D01 OpenWAM final export through the benchmark policy protocol.

An export written by ``export_checkpoint`` names its weights after the step in ``EXPORT_COMPLETE``; a released export
holds ``release`` there and its weights in ``model.safetensors``.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import numpy as np
import os
import torch
from pathlib import Path

from openwam.dataloader.transforms.multiview import assemble_multiview_layout
from openwam.deploy.denoise_schedule import make_schedule
from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
from PIL import Image

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_state_vector, validate_obs_frame
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01, MOBILE_TACTILE
from sharpa_policy_zoo.openwam.contract import (
    ACTION_MODES,
    MIXED_ACTION_MODE,
    decode_actions,
    policy_interface,
    vector_units,
)
from sharpa_policy_zoo.openwam.d01_policy import joint_bounds, joint_names
from sharpa_policy_zoo.openwam.data import DataConfig

RELEASE_MARKER = "release"
"""``EXPORT_COMPLETE`` content of a released export, which carries no training step."""


def export_weights(root: Path) -> tuple[str, Path]:
    """Return the step (or ``release``) of a complete export directory and its weights file."""
    marker = (root / "EXPORT_COMPLETE").read_text().strip()
    if marker == RELEASE_MARKER:
        return marker, root / "model.safetensors"
    return marker, root / f"checkpoint_step_{int(marker)}.safetensors"


class D01InferencePolicy:
    """Generate absolute radian joint commands from one current protocol observation."""

    def __init__(self, final_dir, device="cuda"):
        root = Path(final_dir)
        _, weights = export_weights(root)
        self.spec = json.loads((root / "d01_config.json").read_text())
        spec = self.spec
        track = spec["track"]
        self.interface = policy_interface(track)
        if (
            spec["version"] not in ((1, 3) if track == "core" else (2, 3))
            or spec["joint_names"] != joint_names(track)
            or spec["cameras"] != list(self.interface.camera_keys)
            or spec["embodiment"] != D01.name
            or spec["action_mode"] not in ACTION_MODES
            or spec["units"] != vector_units(track)
            or spec["control_hz"] != D01.control_hz
        ):
            raise ValueError("Unsupported D01 inference contract")
        if any(type(spec[key]) is not int for key in ("image_height", "image_width", "video_stride", "action_horizon")):
            raise ValueError("D01 inference geometry must contain integer dimensions")
        try:
            DataConfig(
                track=track,
                action_mode=spec["action_mode"],
                action_horizon=spec["action_horizon"],
                video_stride=spec["video_stride"],
                image_height=spec["image_height"],
                image_width=spec["image_width"],
                color_jitter=0,
            )
        except (AssertionError, TypeError) as error:
            raise ValueError("Unsupported D01 inference geometry") from error
        if type(spec["denoise_steps"]) is not int or spec["denoise_steps"] < 1:
            raise ValueError("Inference denoise_steps must be a positive integer")
        self.ranges = joint_bounds(json.loads((root / "normalization.json").read_text()), track)
        if self.ranges["action_mode"] != spec["action_mode"] or (
            (spec["version"] == 3) != (spec["action_mode"] == MIXED_ACTION_MODE)
        ):
            raise ValueError("Export and normalization action representations differ")
        self.tactile = spec.get("tactile")
        self.tactile_inputs = ("force",)
        """Fingertip inputs of the ObsFrames; deform3 for tactile exports."""
        if self.tactile is not None:
            # Deform3 tactile exports: the policy model reads the mobile_tactile frames' tactile_deform3 maps.
            from sharpa_policy_zoo.openwam.d01_policy import build_d01_policy

            if track != "mobile" or self.tactile.get("input") != "deform3":
                raise ValueError("Tactile OpenWAM exports support the mobile track with deform3 maps")
            # Frames carry tactile_deform3 only on the mobile_tactile track, which has the same joints and cameras in
            # the same order as mobile, so the state and action vectors are unchanged.
            assert MOBILE_TACTILE.part_keys == self.interface.part_keys
            assert MOBILE_TACTILE.camera_keys == self.interface.camera_keys
            self.interface = MOBILE_TACTILE
            self.tactile_inputs = ("deform3",)
            # The frozen LingBot encoder is not in the export; serving hosts point at their own copies.
            tactile = dict(self.tactile)
            for key, env in (
                ("lingbot_source", "OPENWAM_LINGBOT_SOURCE"),
                ("lingbot_bundle", "OPENWAM_LINGBOT_BUNDLE"),
            ):
                tactile[key] = os.environ.get(env) or tactile.get(key)
            model, cfg, report = build_d01_policy(weights, device=device, track=track, tactile=tactile)
            if report["reinitialized"]:
                raise ValueError("Inference must restore every exported tensor")
            self.load_report = report
        elif os.environ.get("OPENWAM_EMPTY_INIT") == "1":
            from sharpa_policy_zoo.openwam.d01_policy import build_d01_policy

            model, cfg, report = build_d01_policy(weights, device=device, track=track)
            if report["reinitialized"]:
                raise ValueError("Inference must restore every exported tensor")
            self.load_report = report
        else:
            _, model, cfg = build_architecture_from_ckpt_dir(str(weights), weights_required=True)
        if cfg.model.architecture.action_dim != self.interface.dim(
            D01
        ) or cfg.model.architecture.state_dim != self.interface.dim(D01):
            raise ValueError("Exported model dimensions differ from the protocol")
        model.set_dtype_device(torch.bfloat16, torch.device(device))
        if self.tactile is not None:
            model.tactile_context.to(dtype=torch.bfloat16, device=torch.device(device))
        model.init_training_schedulers(1000)
        self.model = model.eval()
        self._prompt_cache = {}

    @torch.inference_mode()
    def predict(self, frame, *, seed=42):
        validate_obs_frame(frame, self.interface, D01, self.tactile_inputs)
        prompt = frame["instruction"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("D01 inference requires a nonempty task instruction")
        spec = self.spec
        keys = spec["cameras"]
        views = {key: Image.fromarray(frame["vision"][key]["color"]) for key in keys}
        canvas = assemble_multiview_layout(views, keys, out_h=spec["image_height"], out_w=spec["image_width"])
        state = obs_state_vector(frame, self.interface, D01)
        from sharpa_policy_zoo.openwam.data import joint_tensor

        normalized = joint_tensor(state, self.ranges["state"], self.spec["track"], self.ranges["version"]).numpy()
        model = self.model
        steps = spec["denoise_steps"]
        shift = model.action_backbone.shift_action
        schedule = make_schedule(
            "sync",
            model.video_scheduler,
            model.action_scheduler,
            num_steps=steps,
            shift=shift,
            shift_video=model.video_backbone.shift_video,
        )
        horizon = spec["action_horizon"]
        tactile = getattr(self, "tactile", None)
        if tactile is not None:
            maps = frame.get("tactile_deform3")
            if not maps or set(maps) != set(MOBILE_TACTILE.tactile_keys):
                raise ValueError("This tactile policy requires tactile_deform3 for all ten fingertips")
            stacked = np.stack([np.asarray(maps[key], dtype=np.uint8) for key in MOBILE_TACTILE.tactile_keys])
            model.tactile_deform3_current = torch.from_numpy(stacked)[None]
        try:
            result = self._generate(model, schedule, prompt, canvas, normalized, seed, steps, shift, horizon)
        finally:
            if tactile is not None:
                model.tactile_deform3_current = None
        prediction = np.asarray(result["actions"], dtype=np.float32)
        if prediction.shape != (horizon, self.interface.dim(D01)) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid D01 action prediction: {prediction.shape}")
        lo, hi = self.ranges["action"]
        # Version 3 inverts the same epsilon-floored scale as native training; versions 1 and 2 have no floor.
        span = np.maximum(hi - lo, 1e-6) if self.ranges["version"] >= 3 else hi - lo
        denormalized = (prediction + 1) * 0.5 * span + lo
        return decode_actions(denormalized, state, self.spec["track"], self.spec["action_mode"])

    def _generate(self, model, schedule, prompt, canvas, normalized, seed, steps, shift, horizon):
        spec = self.spec
        return model.generate(
            schedule=schedule,
            prompt=prompt,
            first_frame_image=canvas,
            num_frames=1 + horizon // spec["video_stride"],
            action_num_frames=horizon + 1,
            height=canvas.height,
            width=canvas.width,
            proprio=torch.from_numpy(normalized[None]),
            seed=seed,
            tiled=False,
            num_inference_steps=steps,
            shift=shift,
            decode_video=False,
            prompt_embed_cache=self._prompt_cache,
        )


class OpenWAMPolicyModel(PolicyModel):
    """Share one inference model and keep the latest observation for each environment."""

    name = "openwam"
    supported_tracks = ("core", "mobile")

    def __init__(self, run_dir: str | Path, device: str = "cuda:0", seed: int = 42):
        super().__init__()
        path = Path(run_dir).resolve()
        final = path if (path / "EXPORT_COMPLETE").is_file() else path / "final"
        self.policy = D01InferencePolicy(final, device=device)
        track = self.policy.spec["track"]
        self.supported_tracks = ("mobile_tactile",) if self.policy.tactile is not None else (track,)
        self.tactile_inputs = self.policy.tactile_inputs
        step, _ = export_weights(final)
        export_name = final.parent.name if final.name == "final" else final.name
        self.version = f"{export_name}/{step}"
        self.seed = seed
        self._latest: dict[int, dict] = {}

    @property
    def action_horizon(self) -> int:
        return int(self.policy.spec["action_horizon"])

    def configure(self) -> None:
        self._latest.clear()

    def reset(self, env_ids: list[int]) -> None:
        self._validate_ids(env_ids)
        for env_id in env_ids:
            self._latest.pop(env_id, None)

    def _validate_ids(self, env_ids):
        if len(env_ids) != len(set(env_ids)) or any(type(i) is not int or not 0 <= i < self.num_envs for i in env_ids):
            raise ValueError(f"Invalid environment ids: {env_ids}")

    def update_obs(self, frames: list[dict]) -> None:
        self._validate_ids([frame["env_idx"] for frame in frames])
        for frame in frames:
            validate_obs_frame(frame, self.interface, self.embodiment, self.tactile_inputs)
            if not isinstance(frame.get("instruction"), str) or not frame["instruction"].strip():
                raise ValueError("D01 observations require a nonempty task instruction")
        self._latest.update((frame["env_idx"], copy.deepcopy(frame)) for frame in frames)

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        self._validate_ids(env_ids)
        for env_id in env_ids:
            if env_id not in self._latest:
                raise ValueError(f"No current observation for environment {env_id}")
        chunks = []
        for env_id in env_ids:
            actions = self.policy.predict(self._latest[env_id], seed=self.seed)
            chunks.append(action_frames_from_matrix(actions, self.interface, self.embodiment))
        return chunks


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_zoo.openwam.server import SessionPolicyServer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run_dir", "--run-dir", type=Path, required=True, help="Training run or exported final directory"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    model = OpenWAMPolicyModel(args.run_dir, device=args.device, seed=args.seed)
    SessionPolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
