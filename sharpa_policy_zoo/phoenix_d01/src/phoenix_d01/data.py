# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Phoenix windows (real frame at t+4, tail-padded actions/frames) from the public Platform H5 reader."""

import numpy as np
import os
import torch
from bisect import bisect_right
from collections import OrderedDict
from torch.utils.data import Dataset

from phoenix_d01.contract import (
    CAMERA_LAYOUT,
    CONTRACT,
    HORIZON,
    MODEL_DIM,
    NATIVE_DIM,
    PROMPT_TEMPLATE,
    VIEW_NAMES,
    encode_actions,
    window_count,
)
from phoenix_d01.normalization import validate_manifest

from sharpa_policy_protocol.spec import MOBILE


def pad_native(values):
    values = np.asarray(values, np.float32)
    if values.shape[-1] != NATIVE_DIM or not np.isfinite(values).all():
        raise ValueError("Invalid mobile69 values")
    result = torch.zeros((*values.shape[:-1], MODEL_DIM), dtype=torch.float32)
    result[..., :NATIVE_DIM] = torch.from_numpy(values.copy())
    return result


def video_rows(row):
    """Return the 9 video rows t, t+4, ..., t+32 of the window observed at ``row`` (before end clamping)."""
    return np.arange(row, row + HORIZON + 1, 4)


def preprocess_images(images):
    """Convert one observation's three D01 camera images to model RGB [3 views,3,1,256,256] in [-1,1]."""
    return torch.stack([preprocess_view([images[key]], key) for key in CAMERA_LAYOUT]).transpose(1, 2).contiguous()


HEAD_SOURCE = (480, 640)
"""Recorded head left-eye size (H, W); it is first reduced to ``HEAD_REDUCED`` with PIL bilinear."""
HEAD_REDUCED = (360, 480)
VIEW_SIZE = (240, 320)
"""Official robotwin.yaml ``train/val_transforms`` Resize (bilinear, antialias) applied to every view."""
MODEL_SIZE = 256


def reduce_head(array):
    """Reduce a recorded 640x480 head frame to 480x360 with PIL bilinear (uint8 in, uint8 out)."""
    from PIL import Image

    return np.asarray(Image.fromarray(array).resize(HEAD_REDUCED[::-1], Image.Resampling.BILINEAR))


def preprocess_view(frames, key, augmentation=None):
    """Convert uint8 HxWx3 ``frames`` of camera ``key`` to [T,3,256,256] in [-1,1].

    Order follows upstream Joint96 ``latent_horizontal``: (head 640x480 -> 480x360) -> ToTensor -> Resize
    240x320 -> camera crop and illumination -> smallest side to 256 (bicubic, antialias) -> center crop
    256 -> color jitter -> ``2x - 1`` clamped. ``augmentation`` holds one window's parameters from
    ``phoenix_d01.augment``; None is the unaugmented serving/validation path.
    """
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import center_crop, resize

    from phoenix_d01.augment import augment_resized_view, augment_source_view

    from sharpa_policy_protocol.spec import CAM_HEAD, D01

    camera = D01.camera(key)
    arrays = [np.asarray(frame) for frame in frames]
    if any(array.dtype != np.uint8 or array.shape != (camera.height, camera.width, 3) for array in arrays):
        raise ValueError(f"Invalid RGB shape/dtype: {key}")
    if key == CAM_HEAD:
        if (camera.height, camera.width) != HEAD_SOURCE:
            raise ValueError("Unexpected head camera size")
        arrays = [reduce_head(array) for array in arrays]
    tensor = torch.from_numpy(np.ascontiguousarray(np.stack(arrays).transpose(0, 3, 1, 2))).float() / 255
    tensor = resize(tensor, list(VIEW_SIZE), interpolation=InterpolationMode.BILINEAR, antialias=True)
    tensor = augment_source_view(tensor, key, augmentation)
    height, width = tensor.shape[-2:]
    ratio = max(MODEL_SIZE / width, MODEL_SIZE / height)
    target = [int(ratio * height + 0.5), int(ratio * width + 0.5)]
    tensor = resize(tensor, target, interpolation=InterpolationMode.BICUBIC, antialias=True)
    tensor = center_crop(tensor, [MODEL_SIZE, MODEL_SIZE])
    tensor = augment_resized_view(tensor, augmentation)
    return (tensor * 2 - 1).clamp(-1, 1)


class PhoenixDataset(Dataset):
    def __init__(self, manifest, split, normalization, *, max_open=2):
        if split not in ("train", "val") or max_open < 1:
            raise ValueError("Invalid split or open-reader limit")
        validate_manifest(manifest)
        normalization.check_manifest(manifest)
        self.manifest, self.normalization, self.split = manifest, normalization, split
        self.sessions = list(getattr(manifest, split))
        self.ends, self.counts = [], []
        self.max_open, self._pid, self._readers = max_open, os.getpid(), OrderedDict()
        total = 0
        for session in self.sessions:
            reader = manifest.reader(session, interface=MOBILE)
            try:
                count = window_count(reader.num_rows)
                self.counts.append(count)
                total += count
                self.ends.append(total)
            finally:
                reader.close()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def location(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        return episode, index - (self.ends[episode - 1] if episode else 0)

    def reader(self, episode):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        if episode not in self._readers:
            self._readers[episode] = self.manifest.reader(self.sessions[episode], interface=MOBILE)
            if len(self._readers) > self.max_open:
                self._readers.popitem(last=False)[1].close()
        self._readers.move_to_end(episode)
        return self._readers[episode]

    def numeric_sample(self, index):
        episode, row = self.location(index)
        reader = self.reader(episode)
        targets, is_pad = reader.action_chunk(row, HORIZON)
        state = reader.states[row]
        image_is_pad = torch.from_numpy(video_rows(row) >= reader.num_rows)
        pad = torch.arange(MODEL_DIM) >= NATIVE_DIM
        instruction = self.manifest.instruction_for(self.sessions[episode])
        return dict(
            contract=CONTRACT,
            action=pad_native(self.normalization.action.encode(encode_actions(targets, state))),
            proprio=pad_native(self.normalization.state.encode(state[None])),
            action_mask=(~pad).expand(HORIZON, MODEL_DIM).clone(),
            proprio_mask=(~pad).expand(1, MODEL_DIM).clone(),
            action_is_pad=torch.from_numpy(is_pad.copy()),
            action_dim_is_pad=pad.clone(),
            proprio_dim_is_pad=pad.clone(),
            camera_is_pad=torch.zeros(3, dtype=torch.bool),
            image_is_pad=image_is_pad,
            video_mask=~image_is_pad,
            video_shape=torch.tensor([3, 3, 9, 256, 256]),
            video_layout="latent_horizontal",
            video_view_names="|".join(VIEW_NAMES),
            embodiment_id=torch.tensor(19),
            instruction=instruction,
            prompt=PROMPT_TEMPLATE.format(task=instruction),
            session=self.sessions[episode],
            observation_row=row,
        )

    def __getitem__(self, index):
        return self.window(index)

    def window(self, index, augmentation=None):
        """Return training window ``index`` with RGB video [3 views,3,9,256,256].

        Frames past the episode end repeat the last frame and are marked in ``image_is_pad``.

        ``augmentation`` is one parameter set shared by all frames and views; it is training-only.
        """
        if augmentation is not None and self.split != "train":
            raise ValueError("RGB augmentation is training-only")
        sample = self.numeric_sample(index)
        episode, row = self.location(index)
        reader = self.reader(episode)
        rows = np.minimum(video_rows(row), reader.num_rows - 1).tolist()
        sample["video"] = (
            torch.stack(
                [preprocess_view([reader.image(key, t) for t in rows], key, augmentation) for key in CAMERA_LAYOUT]
            )
            .transpose(1, 2)
            .contiguous()
        )
        sample["current_images"] = sample["video"][:, :, :1].clone()
        return sample

    def close(self):
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()
