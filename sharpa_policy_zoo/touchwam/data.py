# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""GrimoArena demonstrations for TouchWAM post-training: unified D01 joint actions + Sharpa gray tacmap.

Data comes from ``sharpa_policy_zoo.touchwam.prepare`` (joint states / targets read with
``sharpa_policy_protocol.EpisodeReader``, mobile track, 69-D) plus the recording H5 for images and touch.
Importing this module registers the dataset with TouchWAM as ``d01_grimo_touchwam`` (the type the Hydra
dataloader config names), so TouchWAM itself stays at the pinned upstream commit.

Window at observation row ``t`` (30 Hz). As in the policy protocol, the state of row ``i`` is measured after
the action of row ``i``, so the chunk that follows ``s[t]`` is ``a[t+1 .. t+32]``:

- proprio ``s[t]``; actions ``a[t+1 .. t+32]``;
- video rows ``t, t+4, ..., t+32`` (9 frames), head-left-eye / left wrist / right wrist on the 384x320
  L canvas (head 256x320 on top, wrists 128x160 below; same canvas as the OpenWAM D01 baseline);
- touch history rows ``t-3 .. t``; one future map per future video frame (rows ``t+4 .. t+32``), whose
  streaming context is the history clip ``r-3 .. r`` (as Bench2Dex phase 2, at the native 30 Hz).

Rows past the session's ``end_row`` (manifest, trimmed after success) repeat the last row and are
masked (action steps, video frames, future touch), like the OpenWAM D01 baseline's tail windows.

Actions follow the unified D01 setting (``arm_hand_delta_torso_base_absolute``): arm + hand
relative to the measured state, ``a[t+k] - s[t]``; torso + base absolute. 80-D slots (TouchWAM unified
vector, Sharpa 22-joint named hand slots = joint order of the D01 hand):

    left arm 7 -> 0..6      left hand 22 -> 10..31     right arm 7 -> 34..40
    right hand 22 -> 44..65  torso 8 + base velocity 3 -> 68..78 (TouchWAM padding slots)

Normalization, TouchWAM quantile form ``y = clip((x - q01) / (q99 - q01) * 2 - 1, -c, c)``:

    relative arm / hand   per (step, dim): q01 = -s, q99 = s, s = q99(|delta|) (floor 1e-3), c = 2
                          (Bench2Dex phase 2 "relative dp")
    absolute torso / base per dim, shared by the steps: q01 / q99 of the kept targets, c = 3
                          (ranges < 1e-4 get median -/+ 0.5)
    proprio               per dim q01 / q99, c = 3, same floor

The absolute and proprio clip is 3, not TouchWAM's joint default 1: on grimo24 the 2 % of frames outside
q01..q99 are real task postures (torso / neck in T24, T07, T08, T22 ...), and c = 1 would make them
unreachable; with c = 3 nothing is clipped (largest |y| 2.73) while the scale stays set by the bulk.

Touch: ``simulation/trajectory/demo_0/{initial_physics,physics}/tactile/image``, the Arena TactileManager's
uint8 grayscale depth map (60x60 per fingertip, the same quantity it serves live as ``image``), aligned to
recording rows by ``source_step`` (checked by the prepare step). Labels are area-resized to 32x32,
encoder observations bilinear-resized to 224x224 uint8, regions reordered to TouchWAM's right-then-left
fingertip order. Force is not used (TouchWAM takes one representation per region).
"""
from __future__ import annotations

import h5py
import hashlib
import io
import json
import numpy as np
import torch
from pathlib import Path
from torch.nn import functional as F

import cv2
from PIL import Image
from touchwam.data.bases import BaseDataset
from touchwam.data.registry import register_dataset
from touchwam.data.transforms.multiview import assemble_multiview_layout
from touchwam.data.utils.encode_cache import TEXT_MAX_LENGTH
from touchwam.data.utils.unify_action import map_to_unify, parse_unify_spec
from touchwam.tactile.registry import FINGERTIP_NAMES

DATASET_TYPE = "d01_grimo_touchwam"
STATS_SCHEMA = "d01_grimo_touchwam_stats_v1"
PREPARED_SCHEMA = "d01_grimo_prepared_v1"
ACTION_MODE = "arm_hand_delta_torso_base_absolute"

STEPS = 32
VIDEO_ROWS = np.arange(0, STEPS + 1, 4)  # 9 frames
HISTORY_ROWS = np.arange(-3, 1)
FUTURE_ROWS = np.arange(4, STEPS + 1, 4)  # 8 future touch frames
FPS = 30
UNIFY_DIM = 80
RAW = 69
MAP = 60
LABEL_SIZE, OBS_SIZE = 32, 224

# 69-D mobile vector (sharpa_policy_protocol MOBILE): L arm 7, L hand 22, R arm 7, R hand 22, torso 8, base 3.
RELATIVE = np.zeros(RAW, dtype=bool)
RELATIVE[:58] = True  # arms + hands relative; torso + base absolute
UNIFY_MAP = ["0-6", "10-31", "34-40", "44-65", "68-78"]
REL_CLIP, ABS_CLIP = 2.0, 3.0
REL_FLOOR, RANGE_FLOOR = 1e-3, 1e-4

CAMERA_LAYOUT = ("cam_head", "cam_left_wrist", "cam_right_wrist")  # canvas top, bottom-left, bottom-right
CAMERA_STREAMS = {
    "cam_head": ("binocular", 0),
    "cam_left_wrist": ("wrist_left", None),
    "cam_right_wrist": ("wrist_right", None),
}
CAMERA_SIZE = {"cam_head": (480, 360), "cam_left_wrist": (480, 480), "cam_right_wrist": (480, 480)}  # (w, h)

# Recorded tactile sites (snapshot tactile_descriptors): left thumb..pinky, then right thumb..pinky.
SIM_SITES = tuple(
    f"{side}_{finger}_elastomer"
    for side in ("left", "right")
    for finger in ("thumb", "index", "middle", "ring", "pinky")
)
REGION_NAMES = tuple(FINGERTIP_NAMES)  # right.thumb.tip .. right.pinky.tip, left.thumb.tip ..
SITE_ORDER = np.array([SIM_SITES.index(f"{r.split('.')[0]}_{r.split('.')[1]}_elastomer") for r in REGION_NAMES])
SENSOR = "bench2dex_sim"  # TouchWAM's simulated-Sharpa sensor row
ENCODER = "SharpaWave"
CODEC = "tactile_intensity_v1"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


class PreparedStore:
    """``index.json`` + ``states.npy`` / ``actions.npy`` written by ``prepare.freeze``."""

    def __init__(self, prepared_dir):
        self.dir = Path(prepared_dir).resolve()
        index = self.dir / "index.json"
        self.meta = json.loads(index.read_text())
        if self.meta.get("schema") != PREPARED_SCHEMA:
            raise ValueError(f"{index}: expected schema {PREPARED_SCHEMA}")
        if self.meta.get("action_mode") is not None and self.meta["action_mode"] != "absolute_joint_targets":
            raise ValueError("Prepared arrays must hold absolute joint targets")
        self.digest = _sha256(index)
        self.episodes = self.meta["episodes"]
        self._arrays = None

    @property
    def arrays(self):
        if self._arrays is None:  # memory-mapped: shared page cache across ranks and workers
            self._arrays = (
                np.load(self.dir / "states.npy", mmap_mode="r"),
                np.load(self.dir / "actions.npy", mmap_mode="r"),
            )
        return self._arrays

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state


def to80(x):
    """``[n, 69]`` -> ``([n, 80], [n, 80] bool)`` in the TouchWAM unified slots."""
    out, mask = map_to_unify(np.asarray(x, np.float32), parse_unify_spec(UNIFY_MAP), unify_dim=UNIFY_DIM)
    return out, np.broadcast_to(mask, out.shape).copy()


def windows_of(episode):
    """Observation rows of one session: every row before its last kept row has at least one target."""
    return max(0, int(episode["end_row"]) - 1)


def chunk(states, actions, episode, t):
    """Raw 69-D targets of the window at ``t`` (arm / hand relative) and the padding mask ``[32]``."""
    o, end = int(episode["offset"]), int(episode["end_row"])
    rows = t + 1 + np.arange(STEPS)
    pad = rows > end - 1
    rows = np.minimum(rows, end - 1)
    s = np.asarray(states[o + t], np.float64)
    a = np.asarray(actions[o + rows], np.float64)
    a[:, RELATIVE] -= s[RELATIVE]
    return a, pad, s


# --------------------------------------------------------------------------- statistics


def write_stats(prepared_dir, out, *, split="train", max_windows=400_000, seed=0):
    store = PreparedStore(prepared_dir)
    states, actions = store.arrays
    eps = [e for e in store.episodes if e["split"] == split]
    rng = np.random.default_rng(seed)
    counts = np.array([windows_of(e) for e in eps])
    total = int(counts.sum())
    pick = np.sort(rng.choice(total, size=min(max_windows, total), replace=False))
    offsets = np.r_[0, np.cumsum(counts)]
    rel = []
    for idx in pick:
        e = int(np.searchsorted(offsets, idx, side="right") - 1)
        a, pad, _ = chunk(states, actions, eps[e], int(idx - offsets[e]))
        a = np.abs(a[:, RELATIVE])
        a[pad] = np.nan
        rel.append(a)
    rel = np.stack(rel)  # [N, 32, 58]
    s_rel = np.maximum(np.nanquantile(rel, 0.99, axis=0), REL_FLOOR)  # [32, 58]

    def quantiles(rows):
        lo, hi = np.quantile(rows, 0.01, axis=0), np.quantile(rows, 0.99, axis=0)
        med = np.median(rows, 0)
        narrow = (hi - lo) < RANGE_FLOOR
        lo[narrow], hi[narrow] = med[narrow] - 0.5, med[narrow] + 0.5
        y = (rows - lo) / np.maximum(hi - lo, 1e-6) * 2 - 1
        return lo, hi, narrow, float((np.abs(y) > ABS_CLIP).mean()), float(np.abs(y).max())

    # Every kept target row (1 .. end-1) and every observation row (0 .. end-2) of the split, exactly.
    tgt = np.concatenate([np.asarray(actions[e["offset"] + 1 : e["offset"] + e["end_row"]], np.float64) for e in eps])
    obs = np.concatenate([np.asarray(states[e["offset"] : e["offset"] + e["end_row"] - 1], np.float64) for e in eps])
    a_lo, a_hi, a_narrow, a_clipped, a_ymax = quantiles(tgt[:, ~RELATIVE])
    s_lo, s_hi, s_narrow, s_clipped, s_ymax = quantiles(obs)
    q01 = np.zeros((STEPS, RAW))
    q99 = np.zeros((STEPS, RAW))
    clip = np.zeros((STEPS, RAW))
    q01[:, RELATIVE], q99[:, RELATIVE], clip[:, RELATIVE] = -s_rel, s_rel, REL_CLIP
    q01[:, ~RELATIVE], q99[:, ~RELATIVE], clip[:, ~RELATIVE] = a_lo, a_hi, ABS_CLIP
    stats = {
        "schema": STATS_SCHEMA,
        "dataset_type": DATASET_TYPE,
        "action_mode": ACTION_MODE,
        "joint_names": store.meta["joint_names"],
        "relative_mask": RELATIVE.tolist(),
        "unify_action_map": UNIFY_MAP,
        "unify_state_map": UNIFY_MAP,
        "action": {"q01": q01.tolist(), "q99": q99.tolist(), "clip": clip.tolist()},
        "state": {"q01": s_lo.tolist(), "q99": s_hi.tolist(), "clip": ABS_CLIP},
        "fit": {
            "prepared_index_sha256": store.digest,
            "split": split,
            "episodes": len(eps),
            "windows_total": total,
            "windows_relative_sampled": int(len(pick)),
            "seed": seed,
            "relative": "per (step, dim) q99(|a - s_t|), floor 1e-3, clip 2",
            "absolute": "per dim q01/q99 of kept target rows, clip 3",
            "state": "per dim q01/q99 of observation rows, clip 3",
            "absolute_clipped_fraction": a_clipped,
            "absolute_max_abs_normalized": a_ymax,
            "state_clipped_fraction": s_clipped,
            "state_max_abs_normalized": s_ymax,
            "narrow_action_dims": [store.meta["joint_names"][i] for i in np.flatnonzero(~RELATIVE)[a_narrow]],
            "narrow_state_dims": [store.meta["joint_names"][i] for i in np.flatnonzero(s_narrow)],
        },
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".tmp")
    tmp.write_text(json.dumps(stats))
    tmp.replace(out)
    return stats


def load_stats(path, store):
    stats = json.loads(Path(path).read_text())
    if stats.get("schema") != STATS_SCHEMA or stats.get("action_mode") != ACTION_MODE:
        raise ValueError(f"{path}: not {STATS_SCHEMA} / {ACTION_MODE}")
    if stats["joint_names"] != store.meta["joint_names"] or stats["relative_mask"] != RELATIVE.tolist():
        raise ValueError(f"{path}: joint layout differs from the prepared data")
    if stats["fit"]["prepared_index_sha256"] != store.digest:
        raise ValueError(f"{path}: fitted on another prepared index")
    return stats


# --------------------------------------------------------------------------- dataset


class D01GrimoDataset(BaseDataset):
    training_modality = "video_action_tactile"
    tactile_observation_shape = (OBS_SIZE, OBS_SIZE)
    action_dim = UNIFY_DIM

    def __init__(
        self,
        prepared_dir,
        *,
        split="train",
        stats_path,
        height=384,
        width=320,
        text_cache_dir=None,
        max_episodes=None,
        tasks=None,
    ):
        self.store = PreparedStore(prepared_dir)
        self.split, self.height, self.width = split, height, width
        self._split_episodes = [e for e in self.store.episodes if e["split"] == split]
        eps = list(self._split_episodes)
        self.tasks = sorted(tasks) if tasks else None
        if self.tasks:  # task subset (smoke runs); statistics and text cache stay the full split's
            unknown = set(self.tasks) - {e["task"] for e in eps}
            if unknown:
                raise ValueError(f"Unknown tasks {sorted(unknown)}")
            eps = [e for e in eps if e["task"] in self.tasks]
        if max_episodes:  # smoke runs: spread the subset over every task
            by_task = {}
            for e in eps:
                by_task.setdefault(e["task"], []).append(e)
            per = max(1, int(max_episodes) // max(1, len(by_task)))
            eps = [e for task in sorted(by_task) for e in by_task[task][:per]]
        self.episodes = eps
        counts = np.array([windows_of(e) for e in eps], dtype=np.int64)
        self.offsets = np.r_[0, np.cumsum(counts)]
        if self.offsets[-1] == 0:
            raise ValueError("Empty split")
        self.normalization_stats_path = str(Path(stats_path).resolve())
        self.stats = load_stats(self.normalization_stats_path, self.store)
        a, s = self.stats["action"], self.stats["state"]
        self._q01, self._q99 = np.asarray(a["q01"]), np.asarray(a["q99"])
        self._clip = np.asarray(a["clip"])
        self._s01, self._s99 = np.asarray(s["q01"]), np.asarray(s["q99"])
        self._sclip = float(s["clip"])
        self._text_cache = None
        if text_cache_dir:
            from touchwam.data.utils.encode_cache import TextCache

            self._text_cache = TextCache(text_cache_dir, self)
        self.training_data_contract = {
            "dataset_type": DATASET_TYPE,
            "split": split,
            "prepared_index_sha256": self.store.digest,
            "source_manifest": self.store.meta["source_manifest"],
            "source_manifest_sha256": self.store.meta["source_manifest_sha256"],
            "episodes": len(eps),
            "windows": int(self.offsets[-1]),
            "max_episodes": max_episodes,
            "tasks": self.tasks or sorted({e["task"] for e in eps}),
            "action_mode": ACTION_MODE,
            "joint_names": self.store.meta["joint_names"],
            "relative_mask": RELATIVE.tolist(),
            "unify_action_map": UNIFY_MAP,
            "unify_state_map": UNIFY_MAP,
            "normalization_sha256": _sha256(self.normalization_stats_path),
            "cameras": list(CAMERA_LAYOUT),
            "canvas_hw": [height, width],
            "video_rows": VIDEO_ROWS.tolist(),
            "action_rows": [1, STEPS],
            "training_modality": self.training_modality,
            "tactile_source": "simulation/trajectory/demo_0/{initial_physics,physics}/tactile/image",
            "tactile_fps": FPS,
            "tactile_history_rows": HISTORY_ROWS.tolist(),
            "future_tactile_rows": FUTURE_ROWS.tolist(),
            "tactile_regions": list(REGION_NAMES),
            "tactile_site_order": SITE_ORDER.tolist(),
            "tactile_sensor": SENSOR,
            "tactile_encoder": ENCODER,
            "tactile_codec": CODEC,
            "tactile_observation_shape": [OBS_SIZE, OBS_SIZE],
            "tactile_label_shape": [LABEL_SIZE, LABEL_SIZE],
            "sampling": "uniform_windows_shuffled",
        }

    # ---- text cache hooks (scripts/precompute/build_text_cache.py, TextCache)
    def encode_cache_prompts(self):
        return sorted({e["instruction"] for e in self.episodes})

    def encode_cache_text_signature(self):
        # Signed over the whole split, so task / episode subsets reuse the full split's cache.
        prompts = sorted({e["instruction"] for e in self._split_episodes})
        return {
            "dataset": DATASET_TYPE,
            "split": self.split,
            "prepared_index_sha256": self.store.digest,
            "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
            "max_length": TEXT_MAX_LENGTH,
        }

    def set_epoch(self, epoch):  # the DataLoader reshuffles the windows
        self._epoch = int(epoch)

    def __len__(self):
        return int(self.offsets[-1])

    def normalize_action(self, raw):
        y = (raw - self._q01) / np.maximum(self._q99 - self._q01, 1e-6) * 2.0 - 1.0
        return np.clip(y, -self._clip, self._clip).astype(np.float32)

    def normalize_state(self, raw):
        y = (raw - self._s01) / np.maximum(self._s99 - self._s01, 1e-6) * 2.0 - 1.0
        return np.clip(y, -self._sclip, self._sclip).astype(np.float32)

    def locate(self, index):
        e = int(np.searchsorted(self.offsets, index, side="right") - 1)
        return e, int(index - self.offsets[e])

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        e, t = self.locate(index)
        ep = self.episodes[e]
        end = int(ep["end_row"])
        states, actions = self.store.arrays
        raw, pad, s = chunk(states, actions, ep, t)
        action, action_mask = to80(self.normalize_action(raw))
        action_mask &= ~pad[:, None]
        proprio, proprio_mask = to80(self.normalize_state(s[None]))
        vrows = t + VIDEO_ROWS
        vvalid = vrows <= end - 1
        vrows = np.minimum(vrows, end - 1)
        with h5py.File(ep["path"], "r") as h:
            video = [
                assemble_multiview_layout(
                    {c: _image(h, c, int(r)) for c in CAMERA_LAYOUT}, list(CAMERA_LAYOUT), self.height, self.width
                )
                for r in vrows
            ]
            touch = read_touch(h, t, end)
        cached = {}
        if self._text_cache is not None:
            cached["text_embed"], cached["text_len"] = self._text_cache.get(ep["instruction"])
        return {
            **touch,
            **cached,
            "video": video,
            "vace_video": None,
            "first_frame_image": [video[0]],
            "video_mask": torch.from_numpy(vvalid),
            "action": torch.from_numpy(action),
            "action_mask": torch.from_numpy(action_mask),
            "proprio": torch.from_numpy(proprio),
            "proprio_mask": torch.from_numpy(proprio_mask),
            "prompt": ep["instruction"],
        }

    @classmethod
    def from_config(cls, config, split="train"):
        get = (
            (lambda k, d=None: config.get(k, d))
            if hasattr(config, "get")
            else (lambda k, d=None: getattr(config, k, d))
        )
        if get("normalize_mode") != "quantile" or get("action_mode") != ACTION_MODE:
            raise ValueError(f"{DATASET_TYPE} uses normalize_mode=quantile and action_mode={ACTION_MODE}")
        if list(get("unify_action_map") or []) != UNIFY_MAP or list(get("unify_state_map") or []) != UNIFY_MAP:
            raise ValueError(f"dataloader unify maps must equal {UNIFY_MAP} (deployment reads them)")
        return cls(
            get("prepared_dir"),
            split=split,
            stats_path=get("stats_path"),
            height=get("height", 384),
            width=get("width", 320),
            text_cache_dir=get("text_cache_dir"),
            max_episodes=get("max_episodes"),
            tasks=list(get("tasks")) if get("tasks") else None,
        )


def _image(h, camera, row):
    """Decode one camera at ``row`` exactly as ``sharpa_policy_protocol.EpisodeReader.image`` (PIL RGB)."""
    stream, half = CAMERA_STREAMS[camera]
    ends = h[f"observation/cameras/{stream}/len"]
    start = 0 if row == 0 else int(ends[row - 1])
    data = h[f"observation/cameras/{stream}/data"][start : int(ends[row])]
    img = Image.open(io.BytesIO(data.tobytes())).convert("RGB")
    if half is not None:  # the binocular stream stores left and right eyes side by side
        w = img.width // 2
        img = img.crop((half * w, 0, (half + 1) * w, img.height))
    if camera == "cam_head" and img.size == (640, 480):
        img = img.resize(CAMERA_SIZE[camera], Image.Resampling.BILINEAR)
    if img.size != CAMERA_SIZE[camera]:
        raise ValueError(f"{camera} decoded to {img.size}")
    return img


def tactile_rows(h, lo, hi):
    """Gray maps of recording rows ``lo .. hi`` ([n, 10, 60, 60], recorded site order).

    Recording row 0 is ``initial_physics``; row ``r >= 1`` is ``physics[r - 1]`` (same source_step).
    """
    g = h["simulation/trajectory/demo_0"]
    parts = []
    first = lo
    if lo == 0:
        parts.append(g["initial_physics/tactile/image"][0:1])
        first = 1
    if hi >= first:
        parts.append(g["physics/tactile/image"][first - 1 : hi])
    out = np.concatenate(parts)
    if out.shape[1:] != (10, MAP, MAP) or out.dtype != np.uint8 or len(out) != hi - lo + 1:
        raise ValueError(f"Unexpected tactile image block {out.shape} {out.dtype}")
    return out


def read_touch(h, t, end):
    n = len(REGION_NAMES)
    hist = t + HISTORY_ROWS
    hv = hist >= 0
    fut = t + FUTURE_ROWS
    fv = fut <= end - 1
    fut = np.minimum(fut, end - 1)
    ctx = (fut[:, None] + HISTORY_ROWS[None]).reshape(-1)  # frame-major [F*H], all >= t + 1
    rows = np.r_[hist[hv], fut, ctx]
    lo, hi = int(rows.min()), int(rows.max())
    block = tactile_rows(h, lo, hi)[:, SITE_ORDER]  # TouchWAM region order

    def pick(r):
        return block[np.asarray(r) - lo]

    raw_h = np.zeros((len(HISTORY_ROWS), n, MAP, MAP), np.uint8)
    raw_h[hv] = pick(hist[hv])
    raw_f, raw_c = pick(fut), pick(ctx)

    def labels(x):
        k = x.shape[0]
        return F.interpolate(
            torch.from_numpy(x).reshape(k * n, 1, MAP, MAP).float() / 255, (LABEL_SIZE, LABEL_SIZE), mode="area"
        ).reshape(k, n, 1, LABEL_SIZE, LABEL_SIZE)

    def observation(x, valid=None):
        out = np.zeros((x.shape[0], n, 1, OBS_SIZE, OBS_SIZE), np.uint8)
        for i in range(x.shape[0]):
            if valid is not None and not valid[i]:
                continue
            for j in range(n):
                out[i, j, 0] = cv2.resize(x[i, j], (OBS_SIZE, OBS_SIZE), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(out)

    ht = HISTORY_ROWS.astype(np.float32) / FPS
    ft = FUTURE_ROWS.astype(np.float32) / FPS
    fvalid = np.broadcast_to(fv[:, None], (len(fut), n)).copy()
    return {
        "training_modality": "video_action_tactile",
        "tactile_maps": labels(raw_h),
        "tactile_valid": torch.from_numpy(np.broadcast_to(hv[:, None], (len(hv), n)).copy()),
        "future_tactile_maps": labels(raw_f),
        "future_tactile_valid": torch.from_numpy(fvalid),
        "tactile_observation_maps": observation(raw_h, hv),
        "future_tactile_observation_maps": observation(raw_c),
        "future_tactile_context_valid": torch.from_numpy(np.repeat(fvalid, len(HISTORY_ROWS), axis=0)),
        "tactile_observation_shape": (OBS_SIZE, OBS_SIZE),
        "tactile_observation_spatial_valid": torch.ones(n, 1, OBS_SIZE, OBS_SIZE, dtype=torch.bool),
        "tactile_spatial_valid": torch.ones(n, 1, LABEL_SIZE, LABEL_SIZE, dtype=torch.bool),
        "tactile_query_mask": torch.ones(len(fut), n, dtype=torch.bool),
        "tactile_layout_present": torch.ones(n, dtype=torch.bool),
        "tactile_region_names": list(REGION_NAMES),
        "tactile_sensor_names": [SENSOR] * n,
        "tactile_encoder_names": [ENCODER] * n,
        "tactile_codec": CODEC,
        "tactile_fps": FPS,
        "tactile_native_fps": FPS,
        "tactile_history_times_s": torch.from_numpy(ht),
        "future_tactile_times_s": torch.from_numpy(ft),
        "tactile_history_source_times_s": torch.from_numpy(np.where(hv, ht, np.nan).astype(np.float32)),
        "future_tactile_source_times_s": torch.from_numpy(ft.copy()),
    }


register_dataset(DATASET_TYPE)(D01GrimoDataset)
