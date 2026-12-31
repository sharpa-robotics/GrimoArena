# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Message serialization: msgpack with numpy arrays, and RGB JPEG encoding of frame images."""

from __future__ import annotations

import io
import numpy as np

import msgpack
from PIL import Image

_NDARRAY_EXT = 1


def _encode_default(value):
    if isinstance(value, np.ndarray):
        assert value.dtype != object, "Object arrays cannot be serialized"
        array = np.ascontiguousarray(value)
        header = msgpack.packb([array.dtype.str, list(array.shape)])
        return msgpack.ExtType(_NDARRAY_EXT, header + array.tobytes())
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _decode_ext(code: int, data: bytes):
    assert code == _NDARRAY_EXT, f"Unknown msgpack extension {code}"
    unpacker = msgpack.Unpacker()
    unpacker.feed(data)
    dtype, shape = next(unpacker)
    offset = unpacker.tell()
    return np.frombuffer(data, dtype=np.dtype(dtype), offset=offset).reshape(shape).copy()


def pack(message) -> bytes:
    """Serialize a message of dicts, lists, scalars and numpy arrays."""
    return msgpack.packb(message, default=_encode_default, use_bin_type=True)


def unpack(payload: bytes):
    """Deserialize a message produced by ``pack``; integer dict keys are preserved."""
    return msgpack.unpackb(payload, ext_hook=_decode_ext, raw=False, strict_map_key=False)


def encode_jpeg(rgb: np.ndarray, quality: int = 95) -> bytes:
    """Encode an (H, W, 3) uint8 RGB image as a standard RGB JPEG with full-resolution chroma (4:4:4).

    Recorded episodes store their camera images as 4:4:4 JPEGs, so policies receive the same encoding they were
    trained on rather than Pillow's default 4:2:0, which halves the color resolution.
    """
    assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, f"Expected RGB uint8, got {rgb.shape}"
    buffer = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buffer, format="JPEG", quality=quality, subsampling=0)
    return buffer.getvalue()


def decode_jpeg(data: bytes) -> np.ndarray:
    """Decode a JPEG into an (H, W, 3) uint8 RGB image."""
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def obs_frame_to_wire(frame: dict, jpeg_quality: int | None = 95) -> dict:
    """Return a copy of an ObsFrame whose images are JPEG bytes, or raw arrays when ``jpeg_quality`` is None."""
    if jpeg_quality is None:
        return frame
    vision = {key: {"jpeg": encode_jpeg(camera["color"], jpeg_quality)} for key, camera in frame["vision"].items()}
    return {**frame, "vision": vision}


def obs_frame_from_wire(frame: dict) -> dict:
    """Return an ObsFrame whose images are decoded RGB arrays; the inverse of ``obs_frame_to_wire``."""
    vision = {}
    for key, camera in frame["vision"].items():
        vision[key] = {"color": decode_jpeg(camera["jpeg"]) if "jpeg" in camera else camera["color"]}
    return {**frame, "vision": vision}
