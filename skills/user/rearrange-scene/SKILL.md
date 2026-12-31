---
name: rearrange-scene
description: Generate more layouts of any D01 or Arena scene for scene augmentation. Arena's relation solver moves whole furniture groups to other walls, with their fixtures and robot starts, and puts objects on other surfaces where they fit. With built-in furniture only the objects move. Works for a room scene without tasks and for scenes with tasks, whose tasks follow into every layout. Writes scene JSONs, room USD layers and preview images, and checks in simulation that every task scene starts properly. Use after real2sim-reconstruction and before author-environment. Regenerate the layouts after adding a task if the furniture can move. To vary objects only near their original places use randomization in the task JSON. For the Grimo evaluation settings use eval_settings in projects/grimo/evaluation.
---

# Rearrange scene layouts

## Read the current project

Get the repository root with `git rev-parse --show-toplevel`. Read these as needed:

- The layout specification. Each scene has one, stored next to its scene JSON. Example: the [Grimo room](../../../projects/grimo/scenes/scene_layout.yaml), where furniture changes walls and objects change surfaces.
- The code in `sharpa_d01/scene_layout/`: [classification](../../../sharpa_d01/scene_layout/room.py), [furniture solver](../../../sharpa_d01/scene_layout/solve.py), [object solver](../../../sharpa_d01/scene_layout/objects.py), [output](../../../sharpa_d01/scene_layout/apply.py), [CLI](../../../sharpa_d01/scene_layout/__main__.py), [simulation check](../../../sharpa_d01/scene_layout/check.py), [tests](../../../sharpa_d01/tests/test_scene_layout.py).
- Arena relations and solver: [relations](../../../docs/pages/concepts/object_placement/relations.rst), [solver](../../../docs/pages/concepts/object_placement/solver.rst).

The code of the current checkout takes precedence over this skill. Run `.venv/bin/python` from the repository root.
Solving and writing use only the CPU and do not need Isaac Sim. The simulation check needs a GPU and a ready runtime
(see [setup-arena](../setup-arena/SKILL.md)).

## Place in the workflow

Photos → scene ([real2sim-reconstruction](../real2sim-reconstruction/SKILL.md)) → **this skill: more layouts of the
scene** → tasks ([author-environment](../../developer/author-environment/SKILL.md)) → preview and acceptance
([preview-d01-tasks](../preview-d01-tasks/SKILL.md)).

The input is a room USD (the scene's background), the room scene JSON that references it and the task scene JSONs.
Either kind of JSON may be missing. For a newly reconstructed scene without tasks, give only `room_scene` to generate
layouts of the whole room. When tasks exist, their scenes are written too. Every scene must place the room at the scene
origin: `t_E_O` is zero or absent, with no rotation and no scaling. Otherwise the program stops with an error that
explains this. All positions are computed in the room frame.

How a task written later enters existing layouts: the same specification, room USD, set of scenes and seed always
generate the same `layout.json`. If you changed the room USD or the specification while writing the task (added an
object, changed a surface), the layouts are no longer the same. Regenerate all of them.

- **Only objects move (every block is `fixed: true`):** The furniture stays, and tasks do not affect the object layout of the whole room. After writing a task, rerun with the same seeds. The room scene and room layer of every layout stay the same, and the new task's scene is added. In a task scene, the receivers and the objects operated in place stay where they are. The other objects go to the same surface as in the room scene. On surfaces that hold objects that stay, they are solved again, so their positions differ from the room scene.
- **Furniture moves:** Each task's robot start enlarges the footprint of its furniture group, so adding a task changes the furniture layout of the same seed. Write the tasks first, then generate. If layouts already exist, regenerate and recheck all of them after adding a task. Do not mix them with the earlier layouts.

## How it works

Every movable prim in the room is furniture or an object:

- **Furniture:** the floor-standing pieces of a block (`pieces`), plus everything fixed to them. That is what the specification lists in `fixtures` (name patterns, for example fridge, stove, faucet, towels, decorations) and anything not on a declared surface (inside drawers or cabinets, or hanging). A group moves as one rigid body. A block with `fixed: true` does not move (built-in cabinets).
- **Object:** anything resting on a declared surface (`surfaces`). Things on top of or inside an object move with it (a lid, cups on a tray, cups on a cup rack). The objects of one entry in the specification's `object_groups` move together. The extent of a surface and the headroom above it (up to the next shelf) are computed from the furniture geometry (meshes and implicit shapes such as Cube).

| Step | What it does |
|---|---|
| Classification | Uses bounding boxes to decide what each item rests on: the smallest object first, then the smallest surface, then the smallest furniture piece. Items on the floor belong to the nearest furniture piece. Each task's robot start moves with the original furniture group of the first object in that task's success conditions. The footprint of the group includes the free space of `robot_clearance_m` around the start. Flat items such as rugs do not move. |
| Furniture: draw | Each wall group draws one of its allowed walls (back to the wall, which fixes the yaw) and a slot along the wall. A free-standing group draws a yaw that is a multiple of 90°. Fixed groups stay in place, and drawn slots must not overlap them. If a group does not fit or slots intersect, it draws again. Skipped when everything is fixed. |
| Furniture: solve | Each group is an Arena `PlaceableAsset` box with `On(floor)`, `NextTo(wall)` and `PositionLimitsBox` (within ±15 cm of the slot). The floor, walls and fixed groups are `IsAnchor`. Arena's `ObjectPlacer` solves the problem and judges it with its own checks (on_relation, next_to, no_overlap). If a check fails, a new draw is made. |
| Objects: choose a surface | Each object group has its own random order of surfaces, weighted by area and dependent only on the seed and the group name. It takes the first surface that fits its size and headroom and where it uses no more than `fill` of the remaining area (half by default). Furniture that is disabled in the scene or has no collision has no surfaces. |
| Objects: solve | Each surface is one Arena problem. The surface is an anchored thin plate. Furniture that reaches into the space above the surface and objects that do not move are anchored obstacles. Low obstacles such as towels and place mats are treated as columns up to the headroom, because the solver cannot push objects off them otherwise. Object groups are boxes with `On(surface)`. Their orientation uses `random_yaw_init`. `aligned` groups, and long objects that fit only lengthwise, keep a fixed orientation. If a surface fails the checks, its largest group goes back and chooses another surface. A group that fits nowhere stays on its original furniture. |
| Task scenes | Two kinds of objects stay on their original furniture, together with everything on them, and follow the robot: the task's receivers (receiver/target), and objects judged only by their own state (those that appear only in `asset_cfg` in the success conditions, such as a pressed pump head or an opened door). The object to pick up (subject) and all other objects are randomized as usual, but not onto the furniture that holds a receiver. For objects that changed surface, the position randomization at each reset is turned off (`randomization.placement`, `pose_groups`). With `--objects furniture` all objects stay on their original furniture and only the furniture is rearranged. |
| Output | Each scene gets a layer over the room USD (`rooms/<scene>.usda`). The room path, explicit poses (`t_E_O`), robot start (`t_E_B`) and viewer in the scene JSON are rewritten. Success conditions are relative between objects, so they do not change. |

## Write the specification of a new scene

The specification is one YAML file. Its paths are relative to the file. First list the child prims under the default
prim of the room USD with their bounding boxes, and decide which are structure, furniture and objects:

```bash
.venv/bin/python - <<'EOF'
from pxr import Usd, UsdGeom
stage = Usd.Stage.Open("sharpa_d01/assets/real2sim_kosmo/room.usda")   # Replace with your room USD
root = stage.GetDefaultPrim()
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
for prim in Usd.PrimRange(root):
    if prim.GetPath().pathElementCount - root.GetPath().pathElementCount > 2:   # Only two levels
        continue
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    print(prim.GetPath(), prim.GetTypeName(), None if box.IsEmpty() else (box.GetMin(), box.GetMax()))
EOF
```

| Key | Meaning |
|---|---|
| `room` | The room USD. It must be the same file as the `usd_path` of the background asset in the scene JSONs. |
| `scenes` | Glob of the task scenes (a string or a list), such as `T[0-9][0-9]_*.json`. The task ID is the scene's `task.id`, or the file name without extension if there is none. `--tasks` and the check results use this ID. |
| `room_scene` | Optional. Scene JSON of the whole room without a task. Without it, the room record and preview use only the room USD, and no room scene file is written. |
| `containers` | Optional. Containers whose child prims are the room prims, such as `Background` and `Background/Legacy` in Grimo. By default the room prims are the children of the default prim. |
| `structure` | Paths of prims that never move and are not classified: floor, walls, ceiling, lights. |
| `walls` | The prim of each wall and the side that faces the room interior (`interior: negative_x` and so on). They also define the interior extent of the room. May be omitted when no furniture moves. |
| `wall_gap_m`, `robot_clearance_m` | Gap between a group's back and its wall, and half the side of the free square around a robot start (defaults 0.02 and 0.35). |
| `blocks` | Furniture groups: `pieces` (names or paths of the floor-standing pieces), and `walls` (the walls it may stand against, an empty list for free-standing) or `fixed: true` (built-in, does not move). |
| `surfaces` | Surfaces that can hold objects: `{prim: <furniture piece>, z: <surface height>}`. Add `x`/`y: [min, max]` to use only a part of it (avoid a sink, use only one open compartment, cut off an edge strip). `z` is matched to the upward faces of the furniture, and all faces within ±1.5 cm count. |
| `open_headroom_m` | Object height allowed on surfaces without a shelf above them (default 0.5). |
| `fixtures` | Name patterns of things that rest on a surface but must not move: built-in appliances, faucets, decorations, towels. |
| `object_groups` | Objects that move together, or rules for single objects: `members` (name patterns; several matches form one group), `yaw` (`random` or `aligned`), `surfaces` (surface name patterns). |
| `object_yaw`, `fill` | Default orientation rule for objects not covered by `object_groups` (default `random`), and the share of a surface's remaining area that may be used (default 0.5). |
| `low_obstacle_columns` | Treats obstacles lower than 5 cm on a surface (towels, place mats) as columns up to the headroom during solving. Objects are then not placed on them, and the solver does not get stuck on them (default `true`; Grimo sets `false`). |
| `preview_views` | Views of the preview image, `[top]` (default) or `[top, front]`. Add `front` when surfaces lie above each other (wall cabinets, shelves). The front view shows whether objects rest on their surfaces. |

How to choose:

- **Structure:** Put the floor, walls, windows, ceiling and lights in `structure`. An empty prim without geometry that is used only for collision may be assigned to the nearest furniture without harm.
- **Movable furniture:** Make one block for each set of floor-standing furniture that can move as a unit (a desk with its chair, a bed with its bedside table), and list the walls it may stand against. For furniture that does not stand against a wall, write `walls: []`.
- **Built-in furniture:** Put cabinets, counters, the fridge and so on in one or a few blocks with `fixed: true` and no `walls`. When everything is fixed, only objects move and `random_layout` does no furniture solving (0 solves).
- **Surfaces:** List only surfaces that are visible and reachable. Usually leave out the inside of closed cabinets. Use `x` to split a counter into a left and a right part around a sink. Use `y` to cut off a strip at the back edge.
- **Fixtures:** Things on a surface that belong to the room (faucets, towels, ornaments, built-in appliances) go in `fixtures`. Otherwise they are moved like objects.
- **Tasks:** Receivers and objects judged only by their own state, such as a joint, stay in place automatically, and so does the robot. Other objects may move to other surfaces. If the object to pick up must stay within the robot's reach, limit its surfaces with `surfaces` in `object_groups`.

Check that the classification and surfaces are reasonable before you generate:

```bash
.venv/bin/python - <<'EOF'
from sharpa_d01.scene_layout.room import load_spec, load_scenes, load_room
spec = load_spec("projects/grimo/scenes/scene_layout.yaml")   # Replace with your specification
room = load_room(spec, load_scenes(spec))
for name, block in room.blocks.items():
    print("block", name, "fixed" if block.fixed else block.nominal_wall, sorted(block.members))
for name, s in room.surfaces.items():
    print("surface", name, round(s.z, 3), s.lo.round(3), s.hi.round(3), "headroom", round(s.headroom, 3))
for name, group in room.arrangement.groups.items():
    print("objects", name, group.surface, group.members)
print("unassigned", room.unassigned)
EOF
```

## Generate layouts

`--spec` is required and selects the scene:

```bash
.venv/bin/python -m sharpa_d01.scene_layout --spec <spec> --out <dir> --seed 0 --count 4
.venv/bin/python -m sharpa_d01.scene_layout --spec <spec> --out <dir> --seed 0 --objects furniture   # Rearrange only the furniture
.venv/bin/python -m sharpa_d01.scene_layout --spec <spec> --out <dir> --nominal   # The original layout through the same steps, as a reference
```

Each layout is written to `<dir>/layout_<seed>/`:

- `layout.json`: the wall, yaw, position and members of each furniture group. For each scene under `scenes`, it lists the surface each object group came from and went to, its orientation and position, and the groups that stayed on their original furniture.
- `rooms/<scene>.usda`
- `scenes/<task scene file name>`, and the room scene when the specification has `room_scene`
- `preview.png`

Use the new scenes like the original ones, for example as the `scene_config` of an experiment or with `--scene_config`
in Task Preview. The paths in the scene JSONs are absolute paths on the machine that generated them. Regenerate the
layouts on another machine. Each layout is one process of about 1.4 GB. When memory is limited, cap it with
`systemd-run --user --scope -p MemoryMax=...`. Run at most 4 in parallel.

## Check

Look at `preview.png` first. In the top view, dashed boxes are the footprints of the furniture groups (including the
robot clearance), and solid colored blocks are furniture pieces. Solid black shapes are objects that changed place,
gray outlines are objects that did not move, and arrows are robot starts. If there is a front view, check that the
bottom of every object rests on a dotted surface line and that objects do not overlap. Then check in simulation:

```bash
.venv/bin/python -m sharpa_d01.scene_layout.check --layout <dir>/layout_0000 --gpus 0
```

Each scene in `scenes/` that has a `task` runs in its own process. The check builds and resets it and holds still for
1 s. It writes `check/<task>.json` and the head camera image `check/<task>.jpg` by task ID. The images can serve as a
before and after comparison. It prints the largest displacement of the robot and the objects while holding still, and
whether the task already counts as successful at the start.

- Run the same check on `layout_nominal` as a reference. A displacement clearly larger than in the original layout (more than 3 cm is recorded in `objects_moved`) means that objects interpenetrate or float.
- Success at the start means that the conditions or the placement are wrong.
- Look at the camera images to confirm that the robot faces the right furniture. In the default start pose the head camera looks straight ahead, and the counter is only at the bottom edge of the image. Add `--robot_config <ready pose>` (written from the dataset by `sharpa_d01.evaluation.ready_pose`) to look at the counter.
- Objects that changed surface may be outside the camera image. Look them up under `scenes` in `layout.json`.
- Each task is one process. On a workstation run only one GPU process at a time.
- A layout with only the whole room and no tasks has no task scene to check. Check it after the tasks are written.

## Example

| Scene | Specification | What moves | Measured time (workstation) |
|---|---|---|---|
| Grimo room, 24 tasks | `projects/grimo/scenes/scene_layout.yaml` | 7 furniture groups change walls (the dining table group is free-standing), objects change surfaces | `--nominal` about 4 s; one random layout alone about 1.5 minutes; three in parallel 3.5–4.5 minutes each |

## Delivery

Report the specification, seeds and object mode, the wall of each furniture group in each layout (or that it is fixed),
the surface each task's main objects went to, the check table, and the tasks with problems, with the paths of their
camera images. A static check of parameters or a preview image does not replace the simulation check. After acceptance,
continue with [preview-d01-tasks](../preview-d01-tasks/SKILL.md) and open a task in its new layout with
`--scene_config <dir>/layout_<seed>/scenes/<task scene>.json`.
