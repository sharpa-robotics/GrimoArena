# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Segment current public RGB through a local SAM3 provider."""

import base64
import json
import os
import urllib.error
import urllib.request


def segment_text(frame, camera_name, text):
    import cv2

    if camera_name not in frame["vision"] or not isinstance(text, str) or not text.strip():
        return {"error": "invalid_request", "message": "Expected a public camera and non-empty text"}
    rgb = frame["vision"][camera_name]["color"]
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Failed to encode camera RGB")
    body = {"image_base64": base64.b64encode(png).decode(), "text_prompt": text.strip()}
    port = int(os.environ.get("ARENA_SAM3_PORT", "8114"))
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/segment", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            items = json.load(response)["results"]
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"error": "provider_unavailable", "message": str(exc)}
    return {
        "shape": list(rgb.shape[:2]),
        "results": sorted(items, key=lambda item: item["score"], reverse=True)[:5],
    }
