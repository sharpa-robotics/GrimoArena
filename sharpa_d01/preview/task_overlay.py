# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Draw the desktop task preview outside the camera stream."""

WEB_PANEL_URL_ENV = "SHARPA_D01_TASK_PREVIEW_URL"
"""URL of the task picker serving this preview, set only for its simulation subprocess."""

PREVIEW_REVISION_ENV = "SHARPA_D01_PREVIEW_REVISION"
"""Revision assigned by the preview supervisor when launching a new simulation."""


def _placement_rows(report):
    """Summarize target offsets in centimetres and degrees. The web panel lists all targets."""
    rows = []
    if report["randomized"]:
        for name, rule in report["placement"].items():
            if not rule.get("enabled", True):
                continue
            offsets = []
            for key, label, scale, unit in (
                ("offset_x_m", "X", 100, "cm"),
                ("offset_y_m", "Y", 100, "cm"),
                ("yaw_offset_deg", "Yaw", 1, "deg"),
            ):
                lo, hi = rule.get(key, (0, 0))
                if lo or hi:
                    offsets.append(f"{label} [{lo * scale:g}, {hi * scale:g}] {unit}")
            if rule.get("uniform_orientation"):
                offsets.append("3D rotation")
            if rule.get("follow"):
                offsets.append("Follows " + rule["follow"])
            rows.append((name, "    ".join(offsets) or "Fixed offsets"))
    if len(rows) > 2:
        return [*rows[:2], (f"+ {len(rows) - 2} more", "See web panel")]
    return rows


def draw_task_overlay(imgui, report, can_pull, web_url=None, quality=None, physics_solver=None, physics_status=None):
    """Draw the four sections and return the clickable controls' bounds in ImGui pixels."""
    draw = imgui.get_foreground_draw_list()
    white = imgui.IM_COL32(247, 250, 255, 255)
    muted = imgui.IM_COL32(184, 200, 220, 255)
    blue = imgui.IM_COL32(140, 204, 255, 255)
    green = imgui.IM_COL32(108, 236, 185, 255)
    card = imgui.IM_COL32(13, 23, 38, 235)
    chip = imgui.IM_COL32(47, 65, 86, 255)
    left, right = 32, 366
    y = 16
    line = 24

    def width(text):
        return imgui.calc_text_size(text).x

    def fit(text, space):
        if width(text) <= space:
            return text
        while text and width(text + "...") > space:
            text = text[:-1]
        return text + "..."

    def section(title, detail, height, color=muted):
        nonlocal y
        draw.add_rect_filled((16, y), (right + 16, y + height + 46), card, 10)
        draw.add_text((left, y + 11), blue, title)
        draw.add_text((right - width(detail), y + 11), color, detail)
        y += 35

    def key(x, shortcut, hint):
        size = max(23, width(shortcut) + 12)
        draw.add_rect_filled((x, y), (x + size, y + 20), chip, 4)
        draw.add_text((x + (size - width(shortcut)) / 2, y + 2), white, shortcut)
        draw.add_text((x + size + 7, y + 2), muted, hint)

    # The controls stay visible in unscored scenes as well.
    hz = report.get("sim_hz")
    rate = f"Sim  {hz:.1f} Hz" if hz is not None else "Sim  -- Hz"
    buttons = {}

    def option(value, label, x1, x2, selected):
        bounds = ((x1, y - 3), (x2, y + 23))
        buttons[value] = bounds
        hovered = imgui.is_mouse_hovering_rect(*bounds, clip=False)
        if hovered:
            imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
        fill = imgui.IM_COL32(32, 100, 161, 255) if selected else chip
        draw.add_rect_filled(*bounds, fill, 5)
        color = white if hovered or selected else muted
        draw.add_text(((x1 + x2 - width(label)) / 2, y + 2), color, label)

    extra = (36 if web_url else 0) + (34 if quality else 0) + (34 if physics_solver else 0)
    section("CONTROLS", rate, 4 * line + extra)
    key(left, "Left drag", "Orbit")
    key(203, "Right / middle", "Pan")
    y += line
    key(left, "Wheel", "Zoom")
    key(203, "R", "Reset view")
    y += line
    if can_pull:
        key(left, "Ctrl + right drag", "Pull object")
    key(203, "Backspace", "Reset scene")
    y += line
    key(left, "C", "Cycle colliders")
    key(203, "H", "Toggle panel")
    y += line
    if physics_solver:
        y += 6
        draw.add_text((left, y + 2), muted, physics_status or "Physics (resets)")
        option("mujoco_cpu", "CPU", 163, 262, physics_solver == "mujoco_cpu")
        option("mujoco_warp", "GPU", 266, right, physics_solver == "mujoco_warp")
        y += 28
    if quality:
        y += 6
        key(left, "Q", "Rendering")
        for mode, x1, x2 in (("full", 163, 229), ("performance", 233, right)):
            option(mode, mode.capitalize(), x1, x2, quality == mode)
        y += 28
    if web_url:
        y += 6
        web_button = ((left, y), (right, y + 30))
        buttons["web"] = web_button
        hovered = imgui.is_mouse_hovering_rect(*web_button, clip=False)
        if hovered:
            imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
        fill = imgui.IM_COL32(39, 102, 153, 255) if hovered else imgui.IM_COL32(26, 66, 103, 255)
        draw.add_rect_filled(*web_button, fill, 6)
        draw.add_text((left + 10, y + 6), white, "Open web panel")
        address = fit(web_url.removeprefix("http://"), right - left - 160)
        draw.add_text((right - 32 - width(address), y + 6), white if hovered else blue, address)
        # Draw the external-link arrow even when the active font lacks an arrow glyph.
        tip = (right - 11, y + 10)
        draw.add_line((right - 20, y + 19), tip, white, 1.5)
        draw.add_line((right - 19, y + 10), tip, white, 1.5)
        draw.add_line((right - 11, y + 18), tip, white, 1.5)
        y += 30
    y += 18

    if report["instruction"]:
        instruction = report["instruction"]
        height = imgui.calc_text_size(instruction, wrap_width=right - left).y
        section("TASK INSTRUCTION", report["id"] or "", height)
        draw.add_text(imgui.get_font(), imgui.get_font_size(), (left, y), white, instruction, wrap_width=right - left)
        y += height + 18

    stages = report.get("stages", {})
    if stages:
        done = sum(stage["status"] == "completed" for stage in stages.values())
        success = report["status"] == "success"
        detail = "Success" if success else f"{done} / {len(stages)} complete"
        section("SUCCESS CRITERIA", detail, line * len(stages), green if success else muted)
        for name, stage in stages.items():
            state = stage["status"]
            color = green if state == "completed" else blue if state == "active" and not success else muted
            info = report["stage_labels"][name]
            label = info["label"]
            rule = info["rule"]
            if state == "active" and not success:
                rule += f"    {stage['consecutive_steps']}/{stage['required_steps']}"
            if state == "waiting" or (success and state != "completed"):
                draw.add_circle((left + 5, y + 9), 4, muted)
            else:
                draw.add_circle_filled((left + 5, y + 9), 4, color)
            x = right - width(rule)
            draw.add_text((left + 18, y + 1), color, fit(label, x - left - 26))
            draw.add_text((x, y + 1), color, rule)
            y += line
        y += 18

    rows = _placement_rows(report)
    detail = f"{report['placement_mode'].capitalize()}    Seed {report['seed']}" if report["randomized"] else "Off"
    section("RANDOMIZATION", detail, line * len(rows))
    for name, offsets in rows:
        draw.add_text((left, y + 1), white, fit(name, 110))
        text = fit(offsets, right - left - 120)
        draw.add_text((right - width(text), y + 1), muted, text)
        y += line
    return buttons
