# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Convert the simulated tactile gray maps (60x60 uint8) into the Sharpa tactile input of each tokenizer.

- Background: simulated maps and real Sharpa maps both have a background of 0, so no floor is added.
- Orientation: simulated maps are sampled from Sharpa's 240x240 calibration maps (tactileSensor_map_{TH,4F}_*.npy,
  every 4th pixel), so they already use the pixel frame of the sensor SDK. They need no flip or rotation.
- Value scale: the default multiplies the gray values by 1.2, which brings them closest to real maps without adding
  force information to the image. ``use_force_gain=True`` instead rescales each frame by the ratio of real to simulated
  peak gray at its contact force.
- Resolution: the 60x60 values are put back on the 240 grid at their positions 0, 4, ..., 236 (bilinear) and then
  reduced to 224 with INTER_AREA, as TouchWAM does with real 240x240 frames.
- LingBot reads its own fixed map visuotactile_deformation240_canonical_right_v1 (240x240 deformation to 200 canonical
  points, 3-pixel weights, a separate layout for the thumb). Left-hand maps are flipped along the rows first.
"""

import numpy as np

DEFAULT_GAIN = 1.2
# Ratio of real to simulated median peak gray per contact-force bin, over all fingers; x = log(|F| / N).
FORCE_GAIN_LOG_F = np.array([-1.386, -0.347, 0.347, 1.04, 1.733, 2.426, 3.119])
FORCE_GAIN_RATIO = np.array([0.448, 0.44, 0.802, 1.0, 1.121, 1.261, 1.32])


def decode_sim_frames(group):
    """observation/tactile/<side>/<finger> HDF5 group -> [T,60,60] uint8 (deform/data JPEGs, deform/len end offsets)."""
    import cv2

    data, ends = group["deform/data"][()], group["deform/len"][()].astype(np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    return np.stack([cv2.imdecode(data[a:b], cv2.IMREAD_GRAYSCALE) for a, b in zip(starts, ends)])


def force_gain(frames, fmag, log_f=None, ratio=None):
    """Scale each frame's gray by the real/sim peak ratio at its |F|; frames [...,60,60], fmag [...] in N."""
    log_f = FORCE_GAIN_LOG_F if log_f is None else log_f
    ratio = FORCE_GAIN_RATIO if ratio is None else ratio
    if log_f is None:
        raise ValueError("force gain curve not set")
    g = np.interp(np.log(np.maximum(np.asarray(fmag, np.float32), 0.25)), log_f, ratio)
    return np.clip(frames.astype(np.float32) * g[..., None, None], 0, 255)


def scale_gray(frames, *, gain=DEFAULT_GAIN, fmag=None, use_force_gain=False):
    """Sim gray -> real-like Sharpa gray on the 60x60 grid (float32, 0..255, floor 0)."""
    if use_force_gain:
        return force_gain(frames, fmag)
    return np.clip(frames.astype(np.float32) * gain, 0, 255)


def to_deform240(x):
    """[...,60,60] gray -> [...,240,240] float32 on the native Sharpa pixel grid.

    The sim grid is the calibration map sampled at 240-pixels 0, 4, ..., 236, so 240-pixel r sits at 60-grid r/4;
    bilinear between the 4 neighbours, edge-clamped beyond 59 (pixels 237-239)."""
    x = np.asarray(x, np.float32)
    pos = np.arange(240) / 4.0
    i0 = np.minimum(np.floor(pos).astype(int), 59)
    i1 = np.minimum(i0 + 1, 59)
    w1 = (pos - i0).astype(np.float32)
    w1[i0 == 59] = 0
    rows = x[..., i0, :] * (1 - w1)[:, None] + x[..., i1, :] * w1[:, None]
    return rows[..., i0] * (1 - w1) + rows[..., i1] * w1


def to_unit_map(frames, size, *, floor=0.0, gain=DEFAULT_GAIN, fmag=None, use_force_gain=False):
    """[...,60,60] sim gray -> [...,size,size] float32 in [0,1]: exact 240 back-projection, then INTER_AREA to size
    (what TouchWAM's own reader does to real 240x240 Sharpa frames) when size != 240."""
    import cv2

    x = scale_gray(frames, gain=gain, fmag=fmag, use_force_gain=use_force_gain)
    x = to_deform240(np.clip(x + floor, 0, 255))
    if size != 240:
        lead = x.shape[:-2]
        flat = x.reshape(-1, 240, 240)
        x = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in flat]).reshape(
            *lead, size, size
        )
    return np.clip(x / 255, 0, 1).astype(np.float32)


def touchwam_input(frames, **kw):
    """TouchWAM UnifiedObservationEncoder 'gray' signal: 224x224 in [0,1], sensor SharpaWave."""
    return to_unit_map(frames, 224, **kw)


def trex_input(frames, **kw):
    """T-Rex DeformEncoder: 240x240 in [0,1] (its data had floor 0 or 24; 0 used here)."""
    return to_unit_map(frames, 240, **kw)


def t3_input(frames, **kw):
    """T3 sharpa_sim stem: native 60x60 in [0,1]."""
    floor = kw.pop("floor", 0.0)
    return np.clip(scale_gray(frames, **kw) + floor, 0, 255) / 255


def canonical_right(maps, side):
    """Left-hand maps -> LingBot's canonical right hand: flip rows. Works on [...,H,W] at any resolution.

    Rows run along the pad's lateral x axis (x = 0 at 240-row ~120). Arena uses the same q_DP_S for both hands (equal to
    the URDF *_elastomer links); zero-pose FK of D01-W-HA1.2 puts sensor +x toward the index side on the right hand
    (dot with pinky->index = +0.99) and toward the pinky side on the left (-0.99): sim left maps are anatomically
    mirrored, like real Sharpa SDK left maps (real L vs R contact maps correlate best after a row flip). So the same
    flip applies to sim and real, and sim left needs no flip for TouchWAM / T-Rex (they read SDK-convention maps)."""
    return maps[..., ::-1, :] if side == "left" else maps


LINGBOT_LAYOUT = "visuotactile_deformation240_canonical_right_v1"


def lingbot_input(frames, side, *, num_points=200, device="cpu", **kw):
    """One hand's sim clip [B,T,5,60,60] (thumb, index, middle, ring, pinky) -> LingBot TactileInput.

    Uses LingBot's own fixed native map (240x240 Sharpa deformation -> 200/96/32 canonical points, raw/255) after the
    exact 240 back-projection and the left-hand row flip. T must be a multiple of the bundle's tubelet (2)."""
    import torch

    from data_interfaces.pretraining_sampling import prepare_pretraining_reference_input

    floor = kw.pop("floor", 0.0)
    x = to_deform240(np.clip(scale_gray(frames, **kw) + floor, 0, 255))
    x = np.ascontiguousarray(canonical_right(x, side))
    return prepare_pretraining_reference_input(
        torch.from_numpy(x).to(device), layout_id=LINGBOT_LAYOUT, num_points=num_points
    )
