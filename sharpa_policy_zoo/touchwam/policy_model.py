# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a TouchWAM D01 checkpoint (trained with ``sharpa_policy_zoo.touchwam.data``) through the benchmark protocol.

Track ``mobile_tactile``: 3 RGB cameras, the 69-D mobile joint state and, per fingertip, the TacMap grayscale
depth image ``tactile_image`` (60x60 uint8, the recordings' ``physics/tactile/image``). The model sees exactly
what it was trained on:

- the head / left wrist / right wrist cameras on the 384x320 L canvas;
- the measured state, normalized per dim with the training q01 / q99 (clip as in training), in the
  TouchWAM 80-D slots (left arm 0-6, left hand 10-31, right arm 34-40, right hand 44-65, torso + base 68-78);
- the last 4 control steps of fingertip images (30 Hz, the history of every ``update_obs``), labels
  area-resized to 32x32 and encoder observations bilinear-resized to 224x224, in TouchWAM region order.

It predicts 32 steps (rows t+1 .. t+32 of the training windows): arm and hand relative to the measured state,
torso and base absolute. The server unnormalizes them, adds the state of this request to the relative dims and
returns the first ``--exec_horizon`` absolute ActionFrames (TouchWAM executes 16 of its 32-step chunks).

Checkpoint: ``--run_dir`` holds ``checkpoints/<step>/`` (written by ``export_checkpoint``) or is the TouchWAM run
directory itself; either holds ``checkpoint_step_<step>.safetensors``, ``config.yaml``,
``normalization_stats.json`` and ``training_data_contract.json``. A released checkpoint holds ``model.safetensors``
instead of the step-named weights and is served without ``--step``. The frozen tactile encoder comes from
``TOUCHWAM_TACTILE_ENCODER_ROOT``, by default the checkpoint's ``tactile_encoder`` directory (a link that
``export_checkpoint`` places there, or the copy bundled with a released checkpoint).

Prompts: when the checkpoint directory holds ``prompt_embeds.safetensors`` (TouchWAM's precomputed-prompt format,
written by ``export_checkpoint`` on GPU, the same bf16 UMT5 encoding the server would
do online), the server checks it was made by this checkpoint's UMT5 and tokenizer, never moves UMT5 (10.6 GiB) to
the GPU and serves those prompts only; any other prompt is an error. A 48 GB RTX 4090 needs this: with UMT5 the
server holds ~25 GiB and the Arena runner's later Runs on the same card run out of memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import numpy as np
import os
import torch
from collections import deque
from pathlib import Path
from torch.nn import functional as F

import cv2
from PIL import Image

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_state_vector, validate_obs_frame
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01, MOBILE_TACTILE
from sharpa_policy_zoo.touchwam.upstream import set_runtime_env

DATASET_TYPE = "d01_grimo_touchwam"
ACTION_MODE = "arm_hand_delta_torso_base_absolute"
STEPS = 32
HISTORY = 4
FUTURE_FRAMES = 8
MAP, LABEL, OBS = 60, 32, 224
UNIFY_DIM = 80
CODEC = "tactile_intensity_v1"
log = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _slots(spec: list[str]) -> np.ndarray:
    out = []
    for item in spec:
        a, b = (int(x) for x in str(item).split("-"))
        out += list(range(a, b + 1))
    return np.asarray(out, dtype=np.int64)


def _sensor_key(region: str) -> str:
    """``right.pinky.tip`` -> protocol tactile key ``right_little``."""
    side, finger, _ = region.split(".")
    return f"{side}_{'little' if finger == 'pinky' else finger}"


RELEASE_WEIGHTS = "model.safetensors"
"""Weights file of a released checkpoint, which carries no training step."""


def weights_name(step: int | None) -> str:
    """Return the weights file name of ``step``, or of a released checkpoint when ``step`` is None."""
    return RELEASE_WEIGHTS if step is None else f"checkpoint_step_{step}.safetensors"


def resolve_checkpoint(run_dir: Path, step: int | None) -> Path:
    """Return the checkpoint directory under ``run_dir`` that holds the weights of ``step``."""
    candidates = [run_dir] if step is None else [run_dir / "checkpoints" / str(step), run_dir]
    for candidate in candidates:
        if (candidate / weights_name(step)).is_file():
            return candidate
    hint = " (pass --step for a training run)" if step is None else ""
    raise FileNotFoundError(f"No {weights_name(step)} under {run_dir}{hint}")


class D01TouchWAM:
    """One TouchWAM model: protocol observation + fingertip history -> (32, 69) absolute joint targets."""

    def __init__(
        self,
        ckpt_dir: Path,
        step: int | None,
        device: str = "cuda:0",
        denoise_steps: int = 10,
        prompt_embeds: str | Path | None = None,
    ):
        encoder = Path(ckpt_dir) / "tactile_encoder"
        if encoder.is_dir():
            os.environ.setdefault("TOUCHWAM_TACTILE_ENCODER_ROOT", str(encoder))
        set_runtime_env()
        from touchwam.data.transforms.multiview import assemble_multiview_layout
        from touchwam.serving.denoise_schedule import make_schedule
        from touchwam.training.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

        self._canvas, self._make_schedule = assemble_multiview_layout, make_schedule
        root = Path(ckpt_dir)
        c = json.loads((root / "training_data_contract.json").read_text())
        names = [n for key in MOBILE_TACTILE.part_keys for n in D01.part(key).joint_names]
        expected = {
            "dataset_type": DATASET_TYPE,
            "action_mode": ACTION_MODE,
            "joint_names": names,
            "cameras": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
            "canvas_hw": [384, 320],
            "video_rows": list(range(0, STEPS + 1, 4)),
            "action_rows": [1, STEPS],
            "tactile_fps": 30,
            "tactile_history_rows": [-3, -2, -1, 0],
            "future_tactile_rows": list(range(4, STEPS + 1, 4)),
            "tactile_codec": CODEC,
            "tactile_observation_shape": [OBS, OBS],
            "tactile_label_shape": [LABEL, LABEL],
        }
        bad = {k: (c.get(k), v) for k, v in expected.items() if c.get(k) != v}
        if bad:
            raise ValueError(f"Checkpoint differs from the D01 serving contract: {bad}")
        stats_path = root / "normalization_stats.json"
        if _sha256(stats_path) != c["normalization_sha256"]:
            raise ValueError("normalization_stats.json is not the training statistics")
        stats = json.loads(stats_path.read_text())
        if stats["joint_names"] != names or stats["action_mode"] != ACTION_MODE:
            raise ValueError("Statistics joint layout differs from the protocol")
        self.relative = np.asarray(stats["relative_mask"], dtype=bool)
        self.slots = _slots(c["unify_action_map"])
        if len(self.slots) != len(names) or c["unify_state_map"] != c["unify_action_map"]:
            raise ValueError("Unexpected unified slot map")
        a, s = stats["action"], stats["state"]
        self.q01, self.q99 = np.asarray(a["q01"], np.float64), np.asarray(a["q99"], np.float64)
        self.s01, self.s99 = np.asarray(s["q01"], np.float64), np.asarray(s["q99"], np.float64)
        self.s_clip = float(s["clip"])
        self.regions = list(c["tactile_regions"])
        self.sensor_keys = [_sensor_key(r) for r in self.regions]
        if sorted(self.sensor_keys) != sorted(MOBILE_TACTILE.tactile_keys):
            raise ValueError(f"Tactile regions {self.regions} do not cover the protocol sensors")

        _, model, _ = build_architecture_from_ckpt_dir(str(root / weights_name(step)), weights_required=True)
        embeds_path = Path(prompt_embeds) if prompt_embeds else root / "prompt_embeds.safetensors"
        embeds = None
        if prompt_embeds or embeds_path.is_file():
            from touchwam.serving.prompt_embeds import load_prompt_embeds, release_text_encoder

            embeds = load_prompt_embeds(embeds_path)
            # Refuses a file from another encoder/tokenizer; drops UMT5 before anything reaches the GPU.
            release_text_encoder(model.video_backbone, embeds, dtype=torch.bfloat16, ckpt_dir=root)
        model.set_dtype_device(torch.bfloat16, torch.device(device))
        model.init_training_schedulers(1000)
        self.model = model.eval()
        spec = model.tactile_spec
        encoders = [x["name"] for x in spec["observation_encoder"]["sensors"]]
        n = len(self.regions)
        self.region_ids = np.asarray([spec["region_names"].index(r) for r in self.regions], dtype=np.int64)
        self.sensor_ids = np.full(n, spec["sensor_names"].index(c["tactile_sensor"]), dtype=np.int64)
        self.encoder_ids = np.full(n, encoders.index(c["tactile_encoder"]), dtype=np.int64)
        self.active = torch.zeros(UNIFY_DIM, dtype=torch.bool)
        self.active[torch.from_numpy(self.slots)] = True
        self.denoise_steps = int(denoise_steps)
        # text embeddings by prompt (an eval run has one instruction per task); preloaded when UMT5 was released
        self._prompt_cache: dict = (
            embeds.prompt_cache(device=torch.device(device), dtype=torch.bfloat16) if embeds is not None else {}
        )
        logging.getLogger(__name__).info(
            "prompts: %s",
            (
                f"{len(embeds.rows)} precomputed from {embeds_path}, UMT5 released"
                if embeds is not None
                else "encoded online by UMT5 on the GPU"
            ),
        )

    def tactile_images(self, frame: dict) -> np.ndarray:
        """Fingertip images of one frame in TouchWAM region order, ``(10, 60, 60)`` uint8."""
        maps = frame.get("tactile_image")
        if maps is None:
            raise ValueError("TouchWAM needs tactile_image in every ObsFrame (Arena D01 tactile with deform enabled)")
        return np.stack([np.asarray(maps[k], dtype=np.uint8) for k in self.sensor_keys])

    def _touch(self, history: list[np.ndarray]) -> dict:
        n = len(self.regions)
        raw = np.zeros((HISTORY, n, MAP, MAP), np.uint8)
        valid = np.zeros((HISTORY, n), bool)
        if history:
            raw[-len(history) :] = np.stack(history[-HISTORY:])
            valid[-len(history) :] = True
        maps = (
            F.interpolate(
                torch.from_numpy(raw).reshape(HISTORY * n, 1, MAP, MAP).float() / 255, (LABEL, LABEL), mode="area"
            )
            .reshape(HISTORY, n, 1, LABEL, LABEL)
            .numpy()
        )
        obs = np.zeros((HISTORY, n, 1, OBS, OBS), np.float32)
        for t, i in np.argwhere(valid):
            obs[t, i, 0] = cv2.resize(raw[t, i], (OBS, OBS), interpolation=cv2.INTER_LINEAR)
        obs *= 1 / 255
        return dict(
            tactile_maps=maps,
            tactile_valid=valid,
            tactile_region_ids=self.region_ids,
            tactile_layout_present=np.ones(n, bool),
            tactile_sensor_ids=self.sensor_ids,
            tactile_spatial_valid=np.ones((n, 1, LABEL, LABEL), bool),
            tactile_query_mask=np.ones((FUTURE_FRAMES, n), bool),
            tactile_codec=CODEC,
            tactile_observation_maps=obs,
            tactile_observation_spatial_valid=np.ones((n, 1, OBS, OBS), bool),
            tactile_encoder_ids=self.encoder_ids,
        )

    @torch.inference_mode()
    def predict(self, frame: dict, history: list[np.ndarray], *, seed: int = 42) -> np.ndarray:
        validate_obs_frame(frame, MOBILE_TACTILE, D01, ("gray",))
        prompt = frame["instruction"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("TouchWAM needs a nonempty task instruction")
        cams = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
        canvas = self._canvas({k: Image.fromarray(frame["vision"][k]["color"]) for k in cams}, cams, 384, 320)
        state = obs_state_vector(frame, MOBILE_TACTILE, D01).astype(np.float64)
        y = (state - self.s01) / np.maximum(self.s99 - self.s01, 1e-6) * 2 - 1
        proprio = np.zeros((1, UNIFY_DIM), np.float32)
        proprio[0, self.slots] = np.clip(y, -self.s_clip, self.s_clip)
        m = self.model
        shift = m.action_backbone.shift_action
        schedule = self._make_schedule(
            "sync",
            video_scheduler=m.video_scheduler,
            action_scheduler=m.action_scheduler,
            num_steps=self.denoise_steps,
            shift=shift,
            shift_video=m.video_backbone.shift_video,
        )
        result = m.generate(
            schedule,
            prompt,
            first_frame_image=[canvas],
            num_frames=9,
            action_num_frames=STEPS + 1,
            height=384,
            width=320,
            seed=seed,
            tiled=False,
            num_inference_steps=self.denoise_steps,
            shift=shift,
            decode_video=False,
            proprio=torch.from_numpy(proprio),
            active_action_mask=self.active,
            unnormalize=False,
            prompt_embed_cache=self._prompt_cache,
            **self._touch(history),
        )
        out = result["actions"]
        out = np.asarray(out.detach().float().cpu().numpy() if hasattr(out, "detach") else out, np.float64)
        out = out.reshape(-1, out.shape[-1])
        if out.shape != (STEPS, UNIFY_DIM) or not np.isfinite(out).all():
            raise ValueError(f"Invalid TouchWAM action prediction {out.shape}")
        action = (out[:, self.slots] + 1) * 0.5 * (self.q99 - self.q01) + self.q01
        action[:, self.relative] += state[self.relative]
        return action.astype(np.float32)

    @torch.inference_mode()
    def predict_batch(
        self, frames: list[dict], histories: list[list[np.ndarray]], *, seed: int = 42
    ) -> list[np.ndarray]:
        """predict() for several environments with one denoising loop (batched.generate_vat_batch).

        Same inputs and per-request noise as predict(); a batch of one gives predict()'s result exactly, larger
        batches agree within bf16 kernel differences (A800 check: mean |diff| 0.0035 on actions of mean |a| 0.27).
        """
        from sharpa_policy_zoo.touchwam.batched import generate_vat_batch

        cams = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
        prompts, canvases, proprios, touches, states = [], [], [], [], []
        for frame, history in zip(frames, histories, strict=True):
            validate_obs_frame(frame, MOBILE_TACTILE, D01, ("gray",))
            prompt = frame["instruction"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("TouchWAM needs a nonempty task instruction")
            state = obs_state_vector(frame, MOBILE_TACTILE, D01).astype(np.float64)
            y = (state - self.s01) / np.maximum(self.s99 - self.s01, 1e-6) * 2 - 1
            proprio = np.zeros((1, UNIFY_DIM), np.float32)
            proprio[0, self.slots] = np.clip(y, -self.s_clip, self.s_clip)
            prompts.append(prompt)
            canvases.append(
                self._canvas({k: Image.fromarray(frame["vision"][k]["color"]) for k in cams}, cams, 384, 320)
            )
            proprios.append(proprio)
            touches.append(self._touch(history))
            states.append(state)
        m = self.model
        shift = m.action_backbone.shift_action
        schedule = self._make_schedule(
            "sync",
            video_scheduler=m.video_scheduler,
            action_scheduler=m.action_scheduler,
            num_steps=self.denoise_steps,
            shift=shift,
            shift_video=m.video_backbone.shift_video,
        )
        out = generate_vat_batch(
            m,
            schedule,
            prompts,
            canvases,
            proprios,
            touches,
            [seed] * len(frames),
            num_frames=9,
            action_num_frames=STEPS + 1,
            height=384,
            width=320,
            num_inference_steps=self.denoise_steps,
            shift=shift,
            active_action_mask=self.active,
            prompt_embed_cache=self._prompt_cache,
        )
        actions = []
        for chunk, state in zip(out, states):
            chunk = np.asarray(chunk, np.float64).reshape(-1, chunk.shape[-1])
            if chunk.shape != (STEPS, UNIFY_DIM) or not np.isfinite(chunk).all():
                raise ValueError(f"Invalid TouchWAM action prediction {chunk.shape}")
            action = (chunk[:, self.slots] + 1) * 0.5 * (self.q99 - self.q01) + self.q01
            action[:, self.relative] += state[self.relative]
            actions.append(action.astype(np.float32))
        return actions


class TouchWAMPolicyModel(PolicyModel):
    """Share one model; keep the latest observation and the last 4 fingertip images per environment."""

    name = "touchwam"
    supported_tracks = ("mobile_tactile",)
    tactile_inputs = ("gray",)

    def __init__(
        self,
        run_dir: str | Path,
        step: int | None = None,
        device: str = "cuda:0",
        exec_horizon: int = 16,
        denoise_steps: int = 10,
        seed: int = 42,
        max_batch: int = 10,
        prompt_embeds: str | Path | None = None,
    ):
        super().__init__()
        if not 1 <= exec_horizon <= STEPS:
            raise ValueError(f"exec_horizon must be in [1, {STEPS}]")
        step = None if step is None else int(step)
        ckpt = resolve_checkpoint(Path(run_dir).resolve(), step)
        self.policy = D01TouchWAM(ckpt, step, device=device, denoise_steps=denoise_steps, prompt_embeds=prompt_embeds)
        self.version = f"{ckpt.name}/{'release' if step is None else step}"
        self.exec_horizon, self.seed = int(exec_horizon), int(seed)
        self.max_batch = int(max_batch)
        if self.max_batch < 1:
            raise ValueError("max_batch must be positive")
        self._latest: dict[int, dict] = {}
        self._history: dict[int, deque] = {}

    @property
    def action_horizon(self) -> int:
        return self.exec_horizon

    def configure(self) -> None:
        self._latest.clear()
        self._history.clear()

    def reset(self, env_ids: list[int]) -> None:
        for env_id in env_ids:
            self._latest.pop(env_id, None)
            self._history.pop(env_id, None)

    def update_obs(self, frames: list[dict]) -> None:
        for frame in frames:
            env_id = frame["env_idx"]
            if not 0 <= env_id < self.num_envs:
                raise ValueError(f"Observation env_idx {env_id} outside configured range [0, {self.num_envs})")
            self._history.setdefault(env_id, deque(maxlen=HISTORY)).append(self.policy.tactile_images(frame))
            self._latest[env_id] = frame

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        missing = [env_id for env_id in env_ids if env_id not in self._latest]
        if missing:
            raise ValueError(f"No current observation for environments {missing}")
        chunks = []
        # All requesting environments share one denoising loop, in groups of at most max_batch.
        for start in range(0, len(env_ids), self.max_batch):
            group = env_ids[start : start + self.max_batch]
            batch = self.policy.predict_batch(
                [self._latest[e] for e in group], [list(self._history[e]) for e in group], seed=self.seed
            )
            chunks += [
                action_frames_from_matrix(a[: self.exec_horizon], self.interface, self.embodiment) for a in batch
            ]
        return chunks


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_protocol.server import PolicyServer

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run_dir", "--run-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=None, help="checkpoint step; omit for a released checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--exec_horizon", type=int, default=16, help="ActionFrames executed per 32-step chunk")
    parser.add_argument("--denoise_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_batch", type=int, default=10, help="environments per batched denoising loop (1 = one by one)"
    )
    parser.add_argument(
        "--prompt_embeds",
        type=Path,
        default=None,
        help="precomputed prompts (default: <checkpoint dir>/prompt_embeds.safetensors if present)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    model = TouchWAMPolicyModel(
        args.run_dir,
        args.step,
        device=args.device,
        exec_horizon=args.exec_horizon,
        denoise_steps=args.denoise_steps,
        seed=args.seed,
        max_batch=args.max_batch,
        prompt_embeds=args.prompt_embeds,
    )
    PolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
