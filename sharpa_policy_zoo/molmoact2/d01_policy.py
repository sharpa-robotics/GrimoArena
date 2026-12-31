# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MolmoAct2 mixture, run settings and serving for D01 on the core and mobile tracks.

D01 is registered as a new MolmoAct2 tag per track, as MolmoAct2's experiments/README.md prescribes for a new
embodiment: the 66 joint positions, both arms first (``data.PART_ORDER``), followed on the mobile track by the base
velocity [vx, vy, wz] (measured in the state, commanded in the action), are both the state (discretized into the
prompt, one token per dimension) and the action. Actions are absolute except the joints of the run's
``relative_parts``, which are deltas from the current state; the three
cameras keep the order head, left wrist, right wrist, as the bimanual YAM tag orders top, left, right; actions are
chunks of 30 steps at 30 Hz, like the YAM and SO-100 tags. ``action_dim`` 66, or 69 on the mobile track, makes
MolmoAct2's checkpoint loader widen the action expert's 32-wide input and output layers, copying the pre-trained
columns.
"""

from __future__ import annotations

import dataclasses
import json
import numpy as np
import os
import torch
from pathlib import Path

from sharpa_policy_protocol.spec import D01, LEFT_ARM, LEFT_HAND, RIGHT_ARM, RIGHT_HAND, interface_for_track
from sharpa_policy_zoo.molmoact2.data import (
    CAMERA_KEYS,
    SUPPORTED_TRACKS,
    delta_mask,
    repo_id,
    to_benchmark_order,
    to_molmo_order,
)

SETUP_TYPES = {
    "core": "bimanual sharpa d01 robot with two dexterous hands, torso and neck in simulation",
    "mobile": "bimanual sharpa d01 robot with two dexterous hands, torso, neck and a mobile base in simulation",
}
"""Setup description written into the prompt, per track."""

CONTROL_MODES = {"core": "absolute joint pose", "mobile": "absolute joint pose and base velocity"}
"""Control mode written into the prompt, per track, of runs with absolute actions only."""

ARMS_AND_HANDS = (LEFT_ARM, RIGHT_ARM, LEFT_HAND, RIGHT_HAND)

DELTA_ARMS_AND_HANDS_CONTROL_MODES = {
    "core": "delta joint pose for the arms and hands, absolute joint pose for the torso and neck",
    "mobile": "delta joint pose for the arms and hands, absolute joint pose for the torso and neck, and base velocity",
}
"""Control mode written into the prompt, per track, of runs whose arms and hands are relative."""


def tag(track: str) -> str:
    """Return the MolmoAct2 tag of a track's D01 data, ``sharpa_d01_<track>``; the exported checkpoint's
    norm_stats.json holds its statistics."""
    return f"sharpa_d01_{track}"


def mixture_name(track: str) -> str:
    """Return the MolmoAct2 mixture name of a track's D01 data."""
    return f"sharpa_d01_{track}"


UPSTREAM_DIR = Path(os.environ.get("SHARPA_POLICY_UPSTREAM") or Path(__file__).resolve().parent / ".upstream")
"""MolmoAct2 checkout at the pinned commit, made by setup_env.sh, for its training launcher.
``SHARPA_POLICY_UPSTREAM`` selects the checkout built into a shared environment instead."""

EXPERIMENTS_DIR = UPSTREAM_DIR / "experiments"


@dataclasses.dataclass
class MolmoRunConfig:
    """Training settings saved as ``molmoact2_run.json`` in the run directory and reused for serving.

    The defaults are the full fine-tuning recipe of MolmoAct2's experiments/README.md; every other setting is
    ``launch_scripts/train_lerobot.py``'s default.
    """

    track: str = "core"
    """Benchmark track, ``core`` or ``mobile``; ``mobile`` adds the base velocity to state and action."""

    action_horizon: int = 30
    """Action chunk length of the D01 tag."""

    relative_parts: tuple[str, ...] = ()
    """Joint parts whose targets are deltas from the current state; the other joints and the base velocity commands
    are absolute."""

    max_duration: int = 50_000
    """Optimizer steps."""

    global_batch_size: int = 64
    device_batch_size: int = 8
    """Per-GPU batch. The README's 2 leaves 8 A800s at 15 GB each and takes 5.0 s per step; 8 needs no gradient
    accumulation for the global batch on 8 GPUs and takes 2.9 s per step at 19 GB. The trainer normalizes the loss
    by the global batch, so the step is the same; fewer GPUs accumulate."""

    llm_learning_rate: float = 1e-5
    vit_learning_rate: float = 5e-6
    connector_learning_rate: float = 5e-6
    action_expert_learning_rate: float = 5e-5
    num_flow_timesteps: int = 1
    """Flow-matching timesteps sampled per example in a training step. 1 is the launcher's default and the README's
    recipe; the paper's fine-tuning uses 8 (Table 16) and reports it ahead of 1 on LIBERO (Table 12)."""

    num_workers: int = 4
    data_timeout: int = 900
    save_interval: int = 10_000
    save_num_checkpoints_to_keep: int = 20
    quantiles: str = "exact"
    """q01/q99 of the normalization: ``exact`` over all frames, or ``lerobot`` for LeRobot's frame-weighted mean of
    the episode quantiles, which a converted LeRobot dataset would carry (see ``data.compute_lerobot_stats``). Base
    velocity ranges get ``data.widen_velocity_quantiles`` in both modes."""

    frame_loading_backend: str = "torchcodec_exact"
    """Video loader of MolmoAct2's VLM data, unused by robot data; its TorchCodec preflight needs FFmpeg 4-7 shared
    libraries, and ``av`` skips it on machines without them."""

    @property
    def action_dim(self) -> int:
        """Length of the track's state and action vectors."""
        return interface_for_track(self.track).dim(D01)

    @property
    def delta_mask(self) -> np.ndarray:
        """Mask over the track's benchmark action vector that is True where the target is a delta."""
        return delta_mask(interface_for_track(self.track), self.relative_parts)

    @property
    def control_mode(self) -> str:
        """Control mode written into the prompt."""
        if not self.relative_parts:
            return CONTROL_MODES[self.track]
        assert sorted(self.relative_parts) == sorted(ARMS_AND_HANDS), "Only the arms and hands can be relative"
        return DELTA_ARMS_AND_HANDS_CONTROL_MODES[self.track]

    def save(self, run_dir: Path) -> None:
        (run_dir / "molmoact2_run.json").write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> MolmoRunConfig:
        fields = json.loads(Path(path).read_text())
        fields["relative_parts"] = tuple(fields.get("relative_parts", ()))
        return cls(**fields)

    @classmethod
    def load(cls, run_dir: Path) -> MolmoRunConfig:
        return cls.from_json(run_dir / "molmoact2_run.json")


@dataclasses.dataclass
class RunPaths:
    """Locations of one run's inputs and outputs; ``paths.json`` in the run directory holds the pre-trained model."""

    run_dir: Path
    model_path: Path
    """Pre-trained MolmoAct2 checkpoint in Hugging Face format (allenai/MolmoAct2)."""

    @property
    def manifest(self) -> Path:
        return self.run_dir / "manifest.json"

    @property
    def source(self) -> Path:
        return self.run_dir / "assets" / "h5_source.json"

    @property
    def save_folder(self) -> Path:
        return self.run_dir / "checkpoints"

    def save(self) -> None:
        (self.run_dir / "paths.json").write_text(json.dumps({"model_path": str(self.model_path)}, indent=2) + "\n")

    @classmethod
    def load(cls, run_dir: Path) -> RunPaths:
        return cls(run_dir, Path(json.loads((run_dir / "paths.json").read_text())["model_path"]))


def build_mixture(run: MolmoRunConfig):
    """Return the D01 mixture and tag metadata through MolmoAct2's single-dataset helper."""
    from launch_scripts.data_mixtures import build_single_lerobot_mixture

    assert run.track in SUPPORTED_TRACKS, f"MolmoAct2 is adapted for the {SUPPORTED_TRACKS} tracks, not {run.track!r}"
    return build_single_lerobot_mixture(
        name=mixture_name(run.track),
        tag=tag(run.track),
        repo_ids=[repo_id(run.track)],
        action_key="action",
        state_keys=["observation.state"],
        camera_keys=list(CAMERA_KEYS.values()),
        normalize_gripper=False,
        setup_type=SETUP_TYPES[run.track],
        control_mode=run.control_mode,
        action_horizon=run.action_horizon,
        n_action_steps=run.action_horizon,
        action_dim=run.action_dim,
    )


def train_arguments(run: MolmoRunConfig, paths: RunPaths) -> list[str]:
    """Return the arguments of ``launch_scripts/train_lerobot.py`` for the run: the README's full fine-tuning."""
    assert run.track in SUPPORTED_TRACKS, f"MolmoAct2 is adapted for the {SUPPORTED_TRACKS} tracks, not {run.track!r}"
    return [
        str(paths.model_path),
        mixture_name(run.track),
        f"--max_duration={run.max_duration}",
        f"--device_batch_size={run.device_batch_size}",
        f"--global_batch_size={run.global_batch_size}",
        f"--num_workers={run.num_workers}",
        "--pin_memory=true",
        f"--data.timeout={run.data_timeout}",
        f"--save_interval={run.save_interval}",
        f"--save_num_checkpoints_to_keep={run.save_num_checkpoints_to_keep}",
        f"--save_folder={paths.save_folder}",
        "--packing=false",
        "--dynamic_seq_len=true",
        "--ft_vlm=true",
        "--ft_action_expert=true",
        "--ft_embedding=lm_head",
        "--lora_enable=false",
        f"--llm_learning_rate={run.llm_learning_rate}",
        f"--vit_learning_rate={run.vit_learning_rate}",
        f"--connector_learning_rate={run.connector_learning_rate}",
        f"--action_expert_learning_rate={run.action_expert_learning_rate}",
        f"--num_flow_timesteps={run.num_flow_timesteps}",
        f"--frame_loading_backend={run.frame_loading_backend}",
        # The README logs to Weights & Biases; benchmark runs log to the console only.
        "--wandb=null",
    ]


class D01MolmoPolicy:
    """Serve one exported checkpoint of a track: camera images, state and instruction in, absolute actions out.

    Predicted deltas, the dimensions of ``delta_mask``, are added to the current state.

    The model runs as MolmoAct2's model cards run it: ``predict_action`` with the track's D01 tag, continuous actions,
    10 flow-matching steps and language normalization, in float32 as for the reported experiments, or in bfloat16
    with autocast.
    """

    def __init__(
        self,
        hf_checkpoint: Path,
        track: str,
        delta_mask: np.ndarray,
        device: str = "cuda:0",
        num_steps: int = 10,
        bf16: bool = False,
        enable_cuda_graph: bool = False,
    ):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.interface = interface_for_track(track)
        self.tag = tag(track)
        self.delta_mask = delta_mask
        self.device = torch.device(device)
        self.num_steps = num_steps
        self.bf16 = bf16
        self.enable_cuda_graph = enable_cuda_graph
        dtype = torch.bfloat16 if bf16 else torch.float32
        self.processor = AutoProcessor.from_pretrained(str(hf_checkpoint), trust_remote_code=True)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(str(hf_checkpoint), trust_remote_code=True, dtype=dtype)
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def infer(self, images: dict[str, np.ndarray], state: np.ndarray, instruction: str) -> np.ndarray:
        """Return the absolute actions ``(action_horizon, action_dim)`` for one observation.

        ``state`` and the returned actions are in the track's benchmark order; the model sees MolmoAct2's order.
        """
        kwargs = dict(
            processor=self.processor,
            images=[np.asarray(images[camera], dtype=np.uint8) for camera in CAMERA_KEYS],
            task=instruction,
            state=to_molmo_order(np.asarray(state, dtype=np.float32), self.interface),
            norm_tag=self.tag,
            inference_action_mode="continuous",
            enable_depth_reasoning=False,
            num_steps=self.num_steps,
            normalize_language=True,
            enable_cuda_graph=self.enable_cuda_graph,
        )
        if self.bf16:
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                output = self.model.predict_action(**kwargs)
        else:
            output = self.model.predict_action(**kwargs)
        actions = output.actions
        if torch.is_tensor(actions):
            actions = actions.detach().to(dtype=torch.float32, device="cpu").numpy()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 3:
            assert actions.shape[0] == 1, f"Predicted actions have shape {actions.shape}"
            actions = actions[0]
        actions = to_benchmark_order(actions, self.interface)
        return actions + np.where(self.delta_mask, np.asarray(state, dtype=np.float32), np.float32(0.0))
