# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check that asynchronous video preparation preserves native pixels and propagates failures."""

import numpy as np
import threading

import pytest
from PIL import Image

from sharpa_policy_zoo.openwam.preprocess import prepared_video_batches


def test_prefetched_video_pixels_keep_native_order_and_partial_batch():
    def clips(row):
        return [Image.fromarray(np.full((4, 6, 3), row + frame, dtype=np.uint8)) for frame in range(9)]

    batches = list(prepared_video_batches(clips, list(range(5)), 2, pin_memory=False))
    assert [len(batch) for batch in batches] == [2, 2, 1]
    actual = [clip.numpy() for batch in batches for clip in batch]
    for row in range(5):
        expected = np.stack([np.asarray(frame) for frame in clips(row)])
        np.testing.assert_array_equal(actual[row], expected)
    assert list(prepared_video_batches(clips, [], 2, pin_memory=False)) == []


def test_prefetched_video_error_closes_producer_thread():
    def clips(row):
        if row == 2:
            raise RuntimeError("bad source video")
        return [Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8))]

    with pytest.raises(RuntimeError, match="bad source video"):
        list(prepared_video_batches(clips, list(range(4)), 2, pin_memory=False))
    assert not any(thread.name.startswith("openwam-vae-input") for thread in threading.enumerate())
