# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""On-demand Fast-FoundationStereo estimates from the public head stereo pair."""

import numpy as np
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _session(path):
    import sys

    provider = os.environ.get("ARENA_FASTSTEREO_PROVIDER")
    if provider:
        sys.path.insert(0, provider)
    try:
        import onnxruntime as ort
    finally:
        if provider:
            sys.path.remove(provider)
    if provider and not Path(ort.__file__).resolve().is_relative_to(Path(provider).resolve()):
        raise RuntimeError("Unexpected FastStereo provider")

    if not Path(path).is_file():
        raise FileNotFoundError(f"Set ARENA_FASTSTEREO_ONNX to the Fast-FoundationStereo single ONNX export: {path}")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("FastStereo requires ONNX Runtime with CUDA on the execution machine")
    session = ort.InferenceSession(path, providers=[("CUDAExecutionProvider", {"device_id": 0})])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("FastStereo could not initialize CUDA on the execution machine")
    session.disable_fallback()
    inputs = {item.name: item.shape for item in session.get_inputs()}
    if set(inputs) != {"left_image", "right_image"} or inputs["left_image"] != inputs["right_image"]:
        raise ValueError("Expected the upstream single-model stereo ONNX export")
    return session


def estimate_depth(left, right, calibration):
    """Return float32 optical-Z metres on the original left RGB grid; unknown pixels are NaN."""
    import cv2

    if left.dtype != np.uint8 or right.dtype != np.uint8 or left.shape != right.shape or left.shape[2:] != (3,):
        raise ValueError("Expected two equally sized uint8 RGB images")
    h, w = left.shape[:2]
    K, D = calibration["K_left"], calibration["D_left"]
    Kr, Dr = calibration["K_right"], calibration["D_right"]
    R, t = calibration["R_right_left"], calibration["t_right_left_m"]
    size = (w, h)
    rl, rr, pl, pr, _, _, _ = cv2.stereoRectify(K, D, Kr, Dr, size, R, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    if pr[0, 3] >= 0 or abs(pr[1, 3]) > 1e-6:
        raise ValueError("FastStereo requires a left/right horizontal stereo pair")
    path = os.environ.get("ARENA_FASTSTEREO_ONNX", str(Path.home() / ".cache/faststereo/fast_foundationstereo.onnx"))
    session = _session(path)
    _, _, mh, mw = session.get_inputs()[0].shape
    if not isinstance(mh, int) or not isinstance(mw, int):
        raise ValueError("Export FastStereo with a fixed input height and width")
    feed = {}
    for name, rgb, k, d, rot, proj in (("left_image", left, K, D, rl, pl), ("right_image", right, Kr, Dr, rr, pr)):
        mx, my = cv2.initUndistortRectifyMap(k, d, rot, proj, size, cv2.CV_32FC1)
        image = cv2.resize(cv2.remap(rgb, mx, my, cv2.INTER_LINEAR), (mw, mh))
        image = image.astype(np.float32) / 255
        image -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        image /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        feed[name] = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
    (disp,) = session.run(["disparity"], feed)
    disparity = cv2.resize(disp.reshape(mh, mw).astype(np.float32), size) * (w / mw)
    # For each raw pixel, obtain its normalized optical ray and its position in the rectified view.
    y, x = np.indices((h, w), dtype=np.float32)
    pixels = np.stack((x, y), axis=-1)
    rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, D).reshape(h, w, 2)
    rect = cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, D, R=rl, P=pl).reshape(h, w, 2)
    sampled = cv2.remap(disparity, rect, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    rect_z = rays @ rl[2, :2] + rl[2, 2]
    valid = (sampled > 0) & np.isfinite(sampled) & (rect[..., 0] >= sampled) & (rect_z > 0)
    depth = np.full((h, w), np.nan, np.float32)
    np.divide(-pr[0, 3], sampled * rect_z, out=depth, where=valid)
    return depth


def check_pixels(frame, pixels_xy):
    """Raise ValueError unless ``pixels_xy`` lists integer pixels inside the left head image of a stereo frame."""
    if "stereo_calibration" not in frame:
        raise ValueError("faststereo requires the mobile_stereo track")
    h, w = frame["vision"]["cam_head"]["color"].shape[:2]
    if not isinstance(pixels_xy, (list, tuple)) or not pixels_xy:
        raise ValueError("Pass a non-empty sequence of [u,v] left-image pixels")
    for u, v in pixels_xy:
        if type(u) is not int or type(v) is not int or not (0 <= u < w and 0 <= v < h):
            raise ValueError("Pixel outside the head-left image or noninteger coordinates")


def sample_depth(frame, pixels_xy):
    """JSON-compatible faststereo tool result for pixels in the public left head image."""
    check_pixels(frame, pixels_xy)
    left = frame["vision"]["cam_head"]["color"]
    depth = estimate_depth(left, frame["vision"]["cam_head_right"]["color"], frame["stereo_calibration"])
    return {"depth_m": [float(depth[v, u]) if np.isfinite(depth[v, u]) else None for u, v in pixels_xy]}
