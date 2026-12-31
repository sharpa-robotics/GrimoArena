# Grimo Task Scenes

T01–T24 share the Grimo room (`sharpa_d01/assets/real2sim_kosmo/room.usda`). Each task has its own JSON, which sets the
robot start pose, the task objects and the randomization ranges. The room is at the same position in every task.

| File | Content |
| --- | --- |
| `T01_*.json` – `T24_*.json` | Task scenes: objects, robot start pose, viewpoint, randomization, success conditions |
| `room.json` | The full room, without a task |
| `interactive_room.json` | Room preview: cabinet doors, fridge doors and props can move, without a task |
| `full_room.json` | All assets: every dynamic object of T01–T24 can move, most at their original place in the room, without a task |
| `static_room.json` | Room preview: the whole room is a static collision body, without a task |
| `assets/` | USD files used only by tasks |

## Running

Fetch the assets with `git lfs pull` first. Run the commands below from the repository root.

Switch between the full asset scene and the tasks on a web page:

```bash
.venv/bin/python -m sharpa_d01.preview.task_preview --scene T10_plate_to_rack.json
```

Run a demo. `--num_envs N` makes N copies of the same scene:

```bash
.venv/bin/python -m sharpa_d01.examples.demo \
  --scene_config projects/grimo/scenes/T10_plate_to_rack.json --num_envs 2 --viz ovrtx
```

For policy evaluation, see [grimo_task_eval.yaml](evaluation/grimo_task_eval.yaml).

## Coordinate frame

The room is fixed at the environment origin with zero rotation, so the environment frame E is also the room frame:

- The origin is on the floor in the middle of the room, between the coffee table and the cabinets.
- **x** runs along the short side of the room (about 5.7 m). It points from the sofa and desk side to the cabinet and
  bedside table side.
- **y** runs along the long side of the room (about 11.1 m). It points from the dining table end to the bookcase and
  wardrobe end.
- **z** points up. The floor is at 0.

All poses in the scene JSON use this frame, in meters, with wxyz quaternions. Fixed furniture has the same position in
every task.

## Task start poses

The table lists the default robot pose and the objects randomized at each reset. The JSON values are authoritative. A
heading of 0° faces the cabinets, 90° faces the bookcase and wardrobe, and 180° faces the wall on the desk side.
"→" means that the objects after it move together with the object before it.

| Task | Name (`task.name`) | x, y (m) | Heading | Randomized objects |
| --- | --- | --- | --- | --- |
| T01 | Tidy the desk stationery | −1.770, 4.077 | 180° | `pen_holder_1`, `pen_holder_2` → `marker_1`, `marker_2`, `glue_stick`, `prefilled_glue` |
| T02 | Return the spice bottles | 0.561, −1.979 | 0° | `spice_bottle_1_1`, `spice_bottle_1_2`, `spice_bottle_1_3` |
| T03 | Set the tableware | −1.722, −1.656 | 0° | `blue_plate` → `blue_fork`, `blue_knife` |
| T04 | Shelve the desk book | −1.332, 4.487 | 180° | `desk_book` |
| T05 | Clear the cans into the bin | −0.344, 0.519 | 180° | `red_drink_can`, `silver_drink_can` |
| T06 | Put the apple in the fridge | 0.712, 0.087 | 0° | `apple` |
| T07 | Take the box from the bedside drawer | 0.903, 3.542 | 0° | `bedside_metal_box` |
| T08 | Open the cabinet and take the bowl | 0.561, −1.979 | 0° | `counter_blue_bowl` |
| T09 | Plug the adapter into the power strip | −1.664, 3.213 | 180° | `desk_adapter`, `power_strip` |
| T10 | Hand over the plate and rack it | 0.832, −0.372 | 0° | `counter_pink_plate` |
| T11 | Return the kettle to its base | 0.832, −0.077 | 0° | `kettle`, `kettle_power_base` |
| T12 | Hang the mugs on the mug tree | −0.182, −1.437 | 180° | `tree_red_mug`, `tree_white_mug` |
| T13 | Hang the hanger on the rail | 0.110, 4.430 | 90° | `hanger_1` |
| T14 | Install the light bulb | −1.565, 4.809 | 90° | `lamp_stand`, `bulb_storage_box` → `light_bulb` |
| T15 | Grind pepper into the pan | 0.790, −1.120 | 0° | `pepper_mill`, `hanging_frying_pan` → `pan_toast` |
| T16 | Tong the food into the pan | 0.790, −1.120 | 0° | `kitchen_tongs`, `fried_egg`, `hanging_frying_pan` |
| T17 | Flip the food with a spatula | 0.790, −1.120 | 0° | `wooden_spatula`, `hanging_frying_pan` → `pan_toast` |
| T18 | Sweep up the paper balls | −2.505, 2.430 | 90° | `paper_ball_1`, `paper_ball_2`, `paper_ball_3`, `dustpan` → `desk_brush` |
| T19 | Open and close the scissors | −1.710, 3.680 | 180° | `pen_holder_1` → `scissors`, `glue_stick` |
| T20 | Put the box on the upper shelf | −0.060, 4.290 | 90° | `floor_storage_box` |
| T21 | Push the chair under the desk | −0.300, 3.640 | 180° | `office_chair` |
| T22 | Move the floor box into the bookcase | −0.930, 4.290 | 90° | `floor_storage_box` |
| T23 | Serve the cups to the coffee table | 0.540, −2.370 | 0° | `serving_tray`, `tray_white_mug` |
| T24 | Move the pan from the cabinet to the stove | 0.480, −1.140 | 0° | `hanging_frying_pan` |

To change the start pose, edit `robot` in the JSON (`t_E_B`, `q_E_B`) and do not move the room. It replaces the initial
pose in `robot_config.json`. `viewer` is the default viewpoint of the preview and uses the same frame.

## Randomization

Each task sets its own `randomization`. The robot is one of the randomized objects. Each reset adds one random offset to
the default pose. Offsets do not accumulate:

- `offset_x_m`, `offset_y_m`: along the **robot's default heading**, with x forward and y to the left.
- `yaw_offset_deg`: around the vertical axis.
- `follow`: moves with another object. Its own range is a random offset inside that object, for example food in a pan.
- `pose_groups`: each reset picks one arrangement with equal probability, for example the T05 cans upright or lying
  down.

Ranges should include 0, so that the default pose is itself a valid layout. Each random layout is checked for overlap
between objects and with furniture, and for objects that are no longer on their support surface. A layout with a
conflict is drawn again. After 200 conflicts in a row, the objects return to their default poses and the robot keeps the
last start pose drawn. Sliding off and grasp feasibility are not checked. For the fields and the record format, see
[Scene randomization](../../sharpa_d01/README.md#scene-randomization).

Check the randomization of one task:

```bash
.venv/bin/python -m projects.grimo.tests.grimo_runtime_checks \
  --scene_config projects/grimo/scenes/T22_box_to_shelf.json --output /tmp/grimo-T22-check.json
```

It makes 12 partial resets in two environments. It checks the random ranges, that the environments do not affect each
other, and that disabled objects are not in the simulation. `--cameras` also checks the cameras.

## Objects

Objects come from two sources. `parent_id` and `prim_path` bind an object in the room USD. `usd_path` loads a separate
USD. A bound object without `t_E_O` and `q_E_O` keeps its pose in the room.

The four switches are independent of each other and do not affect `enabled` in the randomization:

| Switch | Effect |
| --- | --- |
| `enabled` | Whether the object is in the simulation. When off, it is in neither physics nor rendering |
| `visible` | Whether the object is visible in simulation and preview. It does not affect physics |
| `collision_enabled` | Whether the object collides |
| `visible_in_replay` | Whether the object is shown as static scenery during evaluation. When omitted, it follows `visible` |

In the T01–T24 task files, every object with an explicit `visible: false` also has `collision_enabled: false`, so its
collision is off in simulation and preview.

A task loads only the objects it needs, for a higher frame rate. During evaluation, the other objects are added back as
static scenery according to `visible_in_replay`.

Rules for choosing objects:

- **Task objects**: T13–T24 load the large furniture within about 2 m of the robot's start area (including its random
  range) and its path. Additional background furniture uses `boundingCube` per collision part. In T13, the desk, the
  bedside table and the two wooden bookcases are shown only as evaluation scenery. The office chair in T19 is always
  hidden.
- **Evaluation scenery**: small items within 0.5 m of the center of the work area, seen from above, have
  `visible_in_replay: false`. Countertops, shelves and large furniture are exempt. Tasks that carry an object between
  areas are checked at both the pick and the place location.

The room keeps its own six panel lights. A dome light with intensity 1500 is added.
