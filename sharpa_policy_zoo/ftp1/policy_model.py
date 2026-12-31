# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve an FTP-1 D01 checkpoint (ftp1_d01 fine-tune, zarr domain ``d01_grimo24_kd20``) through the benchmark protocol.

Track ``mobile_tactile``: 3 RGB cameras, the 69-D mobile joint state and, per fingertip, the TacMap grayscale
depth image ``tactile_image`` (60x60 uint8, the recordings' ``physics/tactile/image``). The model sees what the
zarr conversion (``convert_dataset.py``) and FTP-1's ``dataset_zarr.py`` gave it in training:

- images ``camera_ego_rgb_0`` (head), ``right_wrist_camera_rgb_0``, ``left_wrist_camera_rgb_0`` (the loader's key
  order), each openpi resize_with_pad (PIL bilinear, black pad) to 224x224, scaled to [-1, 1];
- state (1, 120): per arm block [wrist pose 9 = 0 | arm 7 | hand 32 FAAS slots, paper Table 7], right block at 0,
  left at 48, head pose 9 = 0, supplementary 105-115 = torso 5, neck 3, base velocity 3; absolute (proprio rep abs);
- tactile ``right_tactile_fingers`` / ``left_tactile_fingers`` (1, 5, 224, 224, 3): thumb..little gray maps through
  the gray-alignment converter (x1.2, floor 0, exact 240 back-projection, INTER_AREA 224, rounded to uint8),
  replicated to 3 channels; areas 0-4 (right) and 24-28 (left), sensor SharpaWave;
- prompt = the task instruction, stripped, with a final period (as the loader does);
- the checkpoint's own normalization (domain z-score, then shared) through the official FTP1InferenceWrapper.

Output (32, 120): row k is the commanded target a[t+1+k] (training pairs state row t with a[t+1 .. t+32]). With
``action_joint_rep=mix`` the arm and hand slots are relative to the state of this request and the supplementary
slots are absolute; the server adds the state back and returns the first ``--exec_horizon`` absolute ActionFrames.

Checkpoint: ``--run_dir`` holds ``checkpoints/<step>/`` (bench run layout) or ``checkpoints/ftp1/<exp>/<step>/``
(``train.sh``'s WORK_DIR), or is the FTP-1 experiment directory itself (``<exp>/<step>/``); each holds
model.safetensors, hpt_tokenizer/, normalization/, model_config.json, train_config.json and
tactile_input_config_file.json. A released checkpoint holds these files directly in ``--run_dir`` and is served
without ``--step``.
"""

from __future__ import annotations

import argparse
import json
import logging
import numpy as np
import os
import sys
import time
from pathlib import Path

from PIL import Image

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_state_vector, validate_obs_frame
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01, MOBILE_TACTILE

# The PaliGemma tokenizer is read from $OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model, by default from the copy
# under $SHARPA_BENCH_ROOT/pretrained (root ~/sharpa_bench), so openpi does not download it when the server starts.
os.environ.setdefault(
    "OPENPI_DATA_HOME",
    os.path.join(
        os.environ.get("SHARPA_BENCH_ROOT") or os.path.expanduser("~/sharpa_bench"),
        "pretrained",
        "openpi_data",
    ),
)

DOMAIN = "d01_grimo24_kd20"
SIZE = 224
STEPS = 32
DIM = 120
BLOCK = 48  # per arm: wrist pose 9 + arm joints 7 + hand 32
ARM0, HAND0, SUPP0 = 9, 16, 105
SIDE_OFFSET = {"right": 0, "left": BLOCK}
# Paper Table 7: native Sharpa Wave joint order (= D01 hand order) -> FAAS hand slot.
HAND_IDX = np.asarray([1, 2, 3, 26, 4, 7, 6, 8, 9, 12, 11, 13, 14, 17, 16, 18, 19, 25, 22, 21, 23, 24])
# 69-D mobile state / action order (sharpa_policy_protocol.spec MOBILE_TACTILE part keys).
SLICES = {
    "left_arm": slice(0, 7),
    "left_hand": slice(7, 29),
    "right_arm": slice(29, 36),
    "right_hand": slice(36, 58),
    "supp": slice(58, 69),
}
D01_HAND = [
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
]
SUPP = [
    "lower_body_joint_1",
    "lower_body_joint_2",
    "lower_body_joint_3",
    "lower_body_joint_4",
    "lower_body_joint_5",
    "neck_joint_1",
    "neck_joint_2",
    "neck_joint_3",
    "base_vx",
    "base_vy",
    "base_wz",
]
# Camera -> training image key, in the loader's order (dataset_zarr possible_image_keys), which is the order the
# model concatenates the views in.
CAMERAS = (
    ("camera_ego_rgb_0", "cam_head"),
    ("right_wrist_camera_rgb_0", "cam_right_wrist"),
    ("left_wrist_camera_rgb_0", "cam_left_wrist"),
)
FINGERS = ("thumb", "index", "middle", "ring", "little")
TACTILE = {"right_tactile_fingers": ("right", [0, 1, 2, 3, 4]), "left_tactile_fingers": ("left", [24, 25, 26, 27, 28])}
SENSOR = "SharpaWave"
TACTILE_GAIN = 1.2
log = logging.getLogger(__name__)


def check_protocol_layout() -> None:
    """The 69-D protocol order must be the one the zarr conversion sliced (fails loudly if the spec changes)."""
    names = [n for key in MOBILE_TACTILE.part_keys for n in D01.part(key).joint_names]
    expected = (
        [f"left_arm_joint_{i}" for i in range(1, 8)]
        + [f"left_{j}" for j in D01_HAND]
        + [f"right_arm_joint_{i}" for i in range(1, 8)]
        + [f"right_{j}" for j in D01_HAND]
        + SUPP
    )
    if names != expected:
        raise ValueError(f"mobile_tactile joint order differs from the FTP-1 conversion: {names}")


def resize_with_pad(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    """openpi resize_with_pad (keep aspect, black pad, centred), PIL bilinear; same code as the zarr conversion."""
    pil = Image.fromarray(np.asarray(img, dtype=np.uint8))
    w, h = pil.size
    ratio = max(w / size, h / size)
    rw, rh = int(w / ratio), int(h / ratio)
    small = np.asarray(pil.resize((rw, rh), Image.Resampling.BILINEAR))
    out = np.zeros((size, size, 3), np.uint8)
    top, left = (size - rh) // 2, (size - rw) // 2
    out[top : top + rh, left : left + rw] = small
    return out


def camera_native(cam: str, img: np.ndarray) -> np.ndarray:
    """The training frames went through EpisodeReader, which brings the 640x480 head eye to 480x360
    (PIL bilinear) before the zarr conversion's resize_with_pad; do the same two steps here."""
    img = np.asarray(img, dtype=np.uint8)
    if cam == "cam_head" and img.shape[:2] == (480, 640):
        img = np.asarray(Image.fromarray(img).resize((480, 360), Image.Resampling.BILINEAR))
    return img


def state_120(s69: np.ndarray) -> np.ndarray:
    """69-D measured state -> FTP-1 (120,) raw state (zeros in unused slots, as the loader builds it)."""
    x = np.zeros(DIM, np.float64)
    for side, off in SIDE_OFFSET.items():
        x[off + ARM0 : off + ARM0 + 7] = s69[SLICES[f"{side}_arm"]]
        x[off + HAND0 + HAND_IDX] = s69[SLICES[f"{side}_hand"]]
    x[SUPP0 : SUPP0 + 11] = s69[SLICES["supp"]]
    return x


def actions_69(a120: np.ndarray, s69: np.ndarray) -> np.ndarray:
    """(T, 120) raw model actions (arm + hand relative to s69, supplementary absolute) -> (T, 69) absolute targets."""
    out = np.zeros((a120.shape[0], 69), np.float64)
    for side, off in SIDE_OFFSET.items():
        arm, hand = SLICES[f"{side}_arm"], SLICES[f"{side}_hand"]
        out[:, arm] = a120[:, off + ARM0 : off + ARM0 + 7] + s69[arm]
        out[:, hand] = a120[:, off + HAND0 + HAND_IDX] + s69[hand]
    out[:, SLICES["supp"]] = a120[:, SUPP0 : SUPP0 + 11]
    return out


def prompt_text(instruction: str) -> str:
    p = instruction.strip()
    return p if p.endswith(".") else p + "."


class TactileGray:
    """60x60 TacMap gray -> 224x224 uint8 map exactly as the zarr conversion (tacmap_to_sharpa_gray.to_unit_map)."""

    def __init__(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from tacmap_to_sharpa_gray import to_unit_map

        self._fn = to_unit_map

    def __call__(self, maps: np.ndarray) -> np.ndarray:
        return np.round(self._fn(np.asarray(maps, np.uint8), SIZE, gain=TACTILE_GAIN) * 255).astype(np.uint8)


def resolve_checkpoint(run_dir: Path, step: int | None) -> Path:
    """Return the checkpoint directory of ``step`` under ``run_dir``; with no step, ``run_dir`` as a released one."""
    if step is None:
        candidates = [run_dir]
    else:
        # train.sh writes <WORK_DIR>/checkpoints/ftp1/<exp>/<step>/; a run directory with one experiment is found too.
        trained = sorted((run_dir / "checkpoints" / "ftp1").glob(f"*/{step}"))
        candidates = [run_dir / "checkpoints" / str(step), run_dir / str(step), run_dir, *trained[:1]]
    for candidate in candidates:
        if (candidate / "model.safetensors").is_file() and (candidate / "normalization").is_dir():
            return candidate
    if step is None:
        raise FileNotFoundError(f"{run_dir} is not a released FTP-1 checkpoint (pass --step for a training run)")
    raise FileNotFoundError(f"No FTP-1 checkpoint for step {step} under {run_dir}")


class D01FTP1:
    """One FTP-1 model: protocol observations -> (32, 69) absolute joint targets, batched."""

    def __init__(
        self, ckpt_dir: Path, device: str = "cuda:0", denoise_steps: int = 10, seed: int = 42, domain: str = DOMAIN
    ):
        import torch

        from openpi.models.model import Observation
        from openpi.policies.ftp1_inference_wrapper import FTP1InferenceWrapper

        check_protocol_layout()
        self.torch, self.Observation = torch, Observation
        ckpt_dir = Path(ckpt_dir)
        train = json.loads((ckpt_dir / "train_config.json").read_text())
        expected = {
            "proprioception_joint_rep": "abs",
            "action_joint_rep": "mix",
            "disable_history": True,
            "action_down_sample_steps": 1,
            "use_domain_condition": False,
            "single_arm_action_rep_dim": BLOCK,
            "reserved_action_dim": 15,
            "single_hand_num_tactile_areas": 24,
        }
        bad = {k: (train.get(k), v) for k, v in expected.items() if train.get(k) != v}
        if bad:
            raise ValueError(f"Checkpoint training config differs from the D01 serving contract: {bad}")
        tactile_cfg = ckpt_dir / "tactile_input_config_file.json"
        cfg = json.loads(tactile_cfg.read_text())[domain]
        for key, (side, areas) in TACTILE.items():
            entry = cfg[key]
            if entry["function_areas"] != areas or entry["sensor"] != SENSOR or entry["type"] != "image":
                raise ValueError(f"Tactile config {key} {entry} differs from the D01 conversion")
        self.wrapper = FTP1InferenceWrapper(
            str(ckpt_dir),
            domain_name=domain,
            tactile_input_config_file=str(tactile_cfg),
            device=device,
            num_inference_steps=denoise_steps,
        )
        mc = self.wrapper.model_config
        if (mc.action_dim, mc.action_horizon) != (DIM, STEPS) or not mc.use_tactile_input:
            raise ValueError(
                f"Unexpected model config: dim {mc.action_dim}, horizon {mc.action_horizon}, "
                f"tactile {mc.use_tactile_input}"
            )
        if self.wrapper.domain_norm_stats is None:
            raise ValueError(f"No {domain} normalization statistics in {ckpt_dir}")
        self.domain = domain
        self.device = torch.device(device)
        self.denoise_steps = int(denoise_steps)
        self.gray = TactileGray()
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self._tokens: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # ---------------------------------------------------------------- inputs
    def inputs(self, frame: dict) -> dict:
        """Raw (un-normalized) model inputs of one ObsFrame, plus the 69-D state."""
        validate_obs_frame(frame, MOBILE_TACTILE, D01, ("gray",))
        instruction = frame.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("FTP-1 needs a nonempty task instruction")
        maps = frame.get("tactile_image")
        if maps is None:
            raise ValueError("FTP-1 needs tactile_image in every ObsFrame (Arena D01 tactile with deform enabled)")
        s69 = obs_state_vector(frame, MOBILE_TACTILE, D01).astype(np.float64)
        images = {key: resize_with_pad(camera_native(cam, frame["vision"][cam]["color"])) for key, cam in CAMERAS}
        tactiles = {}
        for key, (side, _) in TACTILE.items():
            gray = self.gray(np.stack([np.asarray(maps[f"{side}_{f}"], np.uint8) for f in FINGERS]))  # (5, 224, 224)
            tactiles[key] = np.repeat(gray[None, ..., None], 3, axis=-1)  # (1, 5, 224, 224, 3) uint8
        return {
            "s69": s69,
            "state": state_120(s69)[None],
            "images": images,
            "tactiles": tactiles,
            "prompt": prompt_text(instruction),
        }

    def normalized(self, x: dict) -> dict:
        """The normalized tensors one sample contributes (wrapper normalization = training normalization)."""
        w = self.wrapper
        areas = {key: areas for key, (_, areas) in TACTILE.items()}
        sensors = {key: SENSOR for key in TACTILE}
        state, tactiles = w.normalize_inputs(
            x["state"],
            {k: v.astype(np.float32) for k, v in x["tactiles"].items()},
            tactile_function_areas=areas,
            tactile_sensors=sensors,
        )
        if x["prompt"] not in self._tokens:
            self._tokens[x["prompt"]] = w._tokenize_prompt(x["prompt"])
        tokens, mask = self._tokens[x["prompt"]]
        images = {k: v.astype(np.float32) / 255.0 * 2.0 - 1.0 for k, v in x["images"].items()}
        return {
            "state": np.asarray(state, np.float32),
            "tactiles": tactiles,
            "images": images,
            "tokens": tokens,
            "mask": mask,
        }

    def observation(self, samples: list[dict]):
        torch, dev, b = self.torch, self.device, len(samples)

        def stack(values, dtype):
            return torch.from_numpy(np.stack(values)).to(device=dev, dtype=dtype)

        return self.Observation(
            images={k: stack([s["images"][k] for s in samples], torch.float32) for k, _ in CAMERAS},
            image_masks={k: torch.ones(b, dtype=torch.bool, device=dev) for k, _ in CAMERAS},
            state=stack([s["state"] for s in samples], torch.float32),  # (B, 1, 120)
            tokenized_prompt=stack([s["tokens"] for s in samples], torch.long),
            tokenized_prompt_mask=stack([s["mask"] for s in samples], torch.bool),
            token_ar_mask=None,
            token_loss_mask=None,
            tactiles={
                k: stack([s["tactiles"][k] for s in samples], torch.float32) for k in TACTILE
            },  # (B,1,5,224,224,3)
            tactile_function_areas={
                k: torch.tensor([a] * b, dtype=torch.long, device=dev) for k, (_, a) in TACTILE.items()
            },
            tactile_sensors={k: [SENSOR] * b for k in TACTILE},
            image_function_areas=None,
            domain_names=[self.domain] * b,
            action_masks=None,
        )

    # ---------------------------------------------------------------- inference
    def predict_raw(self, xs: list[dict], noise=None) -> np.ndarray:
        """(B, 32, 120) denormalized model actions for raw inputs ``xs`` (from ``inputs``)."""
        torch = self.torch
        obs = self.observation([self.normalized(x) for x in xs])
        if noise is None:
            noise = torch.randn(
                (len(xs), STEPS, DIM), generator=self.generator, device=self.device, dtype=torch.float32
            )
        with torch.no_grad():
            out = self.wrapper.model.sample_actions(
                device=self.device, observation=obs, noise=noise, num_steps=self.denoise_steps
            )
        out = out.float().cpu().numpy()
        raw = np.stack([self.wrapper.denormalize_action(o) for o in out]).astype(np.float64)
        if raw.shape != (len(xs), STEPS, DIM) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid FTP-1 action prediction {raw.shape}")
        return raw

    def predict_batch(self, frames: list[dict]) -> list[np.ndarray]:
        xs = [self.inputs(f) for f in frames]
        raw = self.predict_raw(xs)
        return [actions_69(r, x["s69"]).astype(np.float32) for r, x in zip(raw, xs, strict=True)]


class FTP1PolicyModel(PolicyModel):
    """Share one model; keep the latest observation per environment and denoise requests together."""

    name = "ftp1"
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
        domain: str = DOMAIN,
    ):
        super().__init__()
        if not 1 <= exec_horizon <= STEPS:
            raise ValueError(f"exec_horizon must be in [1, {STEPS}]")
        if max_batch < 1:
            raise ValueError("max_batch must be positive")
        ckpt = resolve_checkpoint(Path(run_dir).resolve(), None if step is None else int(step))
        self.policy = D01FTP1(ckpt, device=device, denoise_steps=denoise_steps, seed=seed, domain=domain)
        self.version = f"{Path(run_dir).name}/{'release' if step is None else step}"
        self.exec_horizon, self.max_batch = int(exec_horizon), int(max_batch)
        self._latest: dict[int, dict] = {}
        self._calls = 0

    @property
    def action_horizon(self) -> int:
        return self.exec_horizon

    def configure(self) -> None:
        self._latest.clear()

    def reset(self, env_ids: list[int]) -> None:
        for env_id in env_ids:
            self._latest.pop(env_id, None)

    def update_obs(self, frames: list[dict]) -> None:
        for frame in frames:
            env_id = frame["env_idx"]
            if not 0 <= env_id < self.num_envs:
                raise ValueError(f"Observation env_idx {env_id} outside configured range [0, {self.num_envs})")
            self._latest[env_id] = frame

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        missing = [env_id for env_id in env_ids if env_id not in self._latest]
        if missing:
            raise ValueError(f"No current observation for environments {missing}")
        if self._calls == 0:
            f = self._latest[env_ids[0]]
            log.info(
                "first request: cameras %s, instruction %r",
                {k: f["vision"][k]["color"].shape for _, k in CAMERAS},
                f.get("instruction"),
            )
        chunks = []
        start_time = time.perf_counter()
        for start in range(0, len(env_ids), self.max_batch):
            group = env_ids[start : start + self.max_batch]
            batch = self.policy.predict_batch([self._latest[e] for e in group])
            chunks += [
                action_frames_from_matrix(a[: self.exec_horizon], self.interface, self.embodiment) for a in batch
            ]
        self._calls += 1
        if self._calls <= 3 or self._calls % 100 == 0:
            log.info("get_action #%d: %d envs in %.2f s", self._calls, len(env_ids), time.perf_counter() - start_time)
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
    parser.add_argument("--max_batch", type=int, default=10, help="environments per batched denoising call")
    parser.add_argument("--domain", default=DOMAIN)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    model = FTP1PolicyModel(
        args.run_dir,
        args.step,
        device=args.device,
        exec_horizon=args.exec_horizon,
        denoise_steps=args.denoise_steps,
        seed=args.seed,
        max_batch=args.max_batch,
        domain=args.domain,
    )
    PolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
