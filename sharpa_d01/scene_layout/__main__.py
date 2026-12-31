# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Generate layouts of a scene's room, furniture and objects, and its task scenes in each.

    python -m sharpa_d01.scene_layout --spec <scene>/scene_layout.yaml --out layouts/ --seed 0 --count 4 \
        [--tasks T01,T21] [--objects random|furniture]
    python -m sharpa_d01.scene_layout --spec <scene>/scene_layout.yaml --out layouts/ --nominal   # as recorded

The specification names the room USD, the task scenes and the whole-room scene, and lists the furniture blocks,
their walls, the surfaces and the fixtures (projects/grimo/scenes/scene_layout.yaml is an example). Each layout goes
to <out>/layout_<seed>/: layout.json (each block's wall, yaw, position and members, and per scene where each object
group went), rooms/<scene>.usda (a layer over the room per scene that moves its furniture and objects), scenes/<task
scene file> and the whole-room scene (if the specification names one), which run like the source scenes
(scene_config of sharpa_d01 experiments), and preview.png (the whole room with every task's robot start). With
--objects random (the default) the objects go to random surfaces; a task's receivers and the objects it works on in
place stay with their furniture. With --objects furniture every object stays on its furniture.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sharpa_d01.scene_layout.apply import layout_record, layout_scene, plot_layout
from sharpa_d01.scene_layout.objects import SurfaceSolves
from sharpa_d01.scene_layout.room import load_room, load_room_scene, load_scenes, load_spec, task_scenes
from sharpa_d01.scene_layout.solve import nominal_layout, random_layout


def write_layout(
    spec: dict, room, placements, seed, out: Path, tasks: list[str], scenes: dict[str, dict], objects: str
) -> Path:
    """Write one layout's record, room layers, scenes and preview to ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    room_scene, room_scene_path = load_room_scene(spec)
    paths = dict(task_scenes(spec), room=room_scene_path)
    sources = dict(scenes, room=room_scene)
    solves = SurfaceSolves()
    derived, layouts = {}, {}
    for name in ["room", *tasks]:
        layer = (out / "rooms" / f"{name}.usda").resolve()
        scene_dir = paths[name].parent if paths[name] is not None else Path(spec["room"]).parent
        derived[name], layouts[name] = layout_scene(
            room, placements, sources[name], scene_dir, layer, seed, objects, solves
        )
        if paths[name] is None:
            continue
        path = out / "scenes" / paths[name].name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(derived[name], indent=2) + "\n")
    (out / "layout.json").write_text(json.dumps(layout_record(room, placements, seed, layouts), indent=2) + "\n")
    tasks_only = {name: scene for name, scene in derived.items() if name != "room"}
    views = tuple(spec.get("preview_views") or ("top",))
    plot_layout(room, placements, tasks_only, out / "preview.png", title=out.name, objects=layouts["room"], views=views)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, required=True, help="Scene layout specification YAML")
    parser.add_argument("--out", type=Path, required=True, help="Directory for one subdirectory per layout")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the first layout; layout i uses seed + i")
    parser.add_argument("--count", type=int, default=1, help="Number of layouts")
    parser.add_argument("--tasks", default="", help="Comma-separated task IDs to write scenes for; all by default")
    parser.add_argument("--nominal", action="store_true", help="Write only the recorded layout, as layout_nominal")
    parser.add_argument(
        "--objects", choices=("random", "furniture"), default="random", help="Objects to random surfaces or kept"
    )
    args = parser.parse_args(argv)
    spec = load_spec(args.spec)
    scenes = load_scenes(spec)
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()] or sorted(scenes)
    unknown = [task for task in tasks if task not in scenes]
    assert not unknown, f"Unknown tasks {unknown}; the specification's scenes have {sorted(scenes)}"
    # Every task's robot start shapes the blocks, whichever tasks get scenes.
    room = load_room(spec, scenes)
    if args.nominal:
        out = write_layout(
            spec, room, nominal_layout(room), None, args.out / "layout_nominal", tasks, scenes, "furniture"
        )
        print(f"Wrote {out}")
        return 0
    for seed in range(args.seed, args.seed + args.count):
        started = time.monotonic()
        placements, solves = random_layout(room, seed)
        out = write_layout(spec, room, placements, seed, args.out / f"layout_{seed:04d}", tasks, scenes, args.objects)
        walls = ", ".join(
            f"{name}:{'fixed' if room.blocks[name].fixed else p.wall or 'free'}" for name, p in placements.items()
        )
        print(f"Wrote {out} ({solves} furniture solves, {time.monotonic() - started:.0f} s): {walls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
