---
name: preview-d01-tasks
description: Start the OVRTX third-person preview and the bilingual web page for a custom D01 scene or a Grimo task. The simulation window shows the general controls. The page shows the task instruction, live stage checks, randomization ranges and an interactive 3D model of D01 that follows the measured pose. The preview has no time limit, and seeds, resampling and robot joints can be changed. Use to accept the output of real2sim-reconstruction or author-environment, and to check object interaction and task success conditions by hand.
---

# D01 Task Preview

## Read the current project

Get the repository root with `git rev-parse --show-toplevel`. Read these as needed:

- The section on `--preview third_person` in the [D01 README](../../../sharpa_d01/README.md): window controls and the pull line.
- The [Task Preview server](../../../sharpa_d01/preview/task_preview.py) and its [page](../../../sharpa_d01/preview/task_preview.html): actual parameters, ports and states.
- The [demo CLI](../../../sharpa_d01/examples/demo.py): parameters for previewing a single scene.

The code of the current checkout takes precedence over this skill. If parameters or defaults have changed, use the
actual values and say what differs. Run `.venv/bin/python` from the repository root as the host user. If the runtime is
not ready, use [setup-arena](../setup-arena/SKILL.md).

Git LFS manages the robot, room and object models. `git lfs pull` gets all of them, and no other download is needed. On
`USD missing` or `USD not downloaded`, run `git lfs install && git lfs pull` in the repository root and start the
preview again.

## Choose the entry point

| Need | Entry point |
|---|---|
| Browse and switch between the full asset scene and the Grimo tasks | The web Task Preview, `sharpa_d01.preview.task_preview` |
| Look at one D01 scene, with the Home start pose and the web joint panel | `sharpa_d01.preview.task_preview --scene_config <scene JSON>` |
| Look only at the whole-body demo motion in one scene | `sharpa_d01.examples.demo --preview third_person` |

The preview keeps running. Start it in a terminal that the user can see and stop with Ctrl+C. Run only one preview at a
time. Each preview process needs up to about 10 GB of memory. When memory is short, limit it with
`systemd-run --user --scope -p MemoryMax=...`.

```bash
.venv/bin/python -m sharpa_d01.preview.task_preview --scene T16_tongs_food_to_pot.json
```

The default address is `http://127.0.0.1:8790` and the window is 1600×900. Change them with `--port`, `--window_width`,
`--window_height` and `--preview_fps`. If the port is in use, choose another `--port`. Do not stop someone else's
service.

Task Preview uses the CPU physics solver by default. Choose the backend at start with `--physics cpu` or
`--physics gpu`. CPU physics uses native MuJoCo and the CPU control SDK, while states and rendering still use CUDA. GPU
physics uses standard MuJoCo Warp. The preview uses the single-environment `D01SimulatorInterface`, and the backend
choice affects only the current preview. The interactive demo with several environments uses the GPU by default.

By default the preview follows the wall clock by `env.step_dt`. The D01 target is 30 control steps per second, and each
step advances 8 physics steps of 1/240 s. The window refreshes at most 30 times per second by default. `--preview_fps`
controls only the image. `--no-realtime` turns off only the synchronization with the wall clock. To confirm the running
speed, wait for initialization to finish. Then divide the difference of `step` between two reads of `/api/joints` by the
wall-clock time, and compare with `Sim … Hz` in the side panel. Do not report the configured rate or the window refresh
rate as the measured step rate.

The image quality defaults to `--render-quality full`, which uses the original synchronous OVRTX rendering. It suits
checks of geometry, materials and reflections. When the user wants real-time interaction, use
`--render-quality performance`. It enables asynchronous rendering, DLSS Performance and two light bounces, and the image
may be one frame late. One bounce less loses indirect light, and the Grimo tasks become about a quarter darker on
average. Performance therefore multiplies the exposure of the preview camera (`exposure:responsivity`) by
`PERFORMANCE_EXPOSURE` (1.45, see [third_person_preview.py](../../../sharpa_d01/preview/third_person_preview.py)).
Switching back to Full restores 1.0. Scenes with much indirect light stay slightly darker, and views lit mainly by
direct light become slightly brighter. Switch with `Q` in the simulation window, the quality buttons under `CONTROLS`,
or `Rendering` in the top bar of the page. The switch changes only the current preview camera and keeps the view, joint
targets, task progress and random layout. It causes a short pause. Both qualities share the same physics configuration.

When [real2sim-reconstruction](../real2sim-reconstruction/SKILL.md) or
[author-environment](../../developer/author-environment/SKILL.md) delivers a scene, pass the final JSON with
`--scene_config`. Relative and absolute paths work, and so do scenes without a `task`. If a task exists, choose the file
that has the success conditions. The example below loads Grimo T01. The page then lists only the given file, and
`--scene` cannot be passed at the same time. Also check the port of the joint panel (default 8791). If it is in use,
choose another with `--joint_panel_port`.

```bash
.venv/bin/python -m sharpa_d01.preview.task_preview --scene_config projects/grimo/scenes/T01_return_desk_stationery.json
```

```bash
.venv/bin/python -m sharpa_d01.examples.demo --viz ovrtx --num_envs 1 --preview third_person \
  --scene_config projects/grimo/scenes/T15_grind_pepper_into_pan.json
```

If the scene JSON has no `viewer`, give the view of a single-scene preview with `--preview_eye` and
`--preview_lookat` (environment coordinates, meters). The web entry point uses a view from above and behind the robot
automatically.

## Preview interface

Open the page at the address the server prints. Add `/?lang=zh` for the Chinese version. Keep the OVRTX window with D01
open as well. The top left of the simulation window shows, in this order, the controls, the task instruction, the stage
checks and the randomization. The page starts with the task name and instruction. The task and the randomization are on
the left, and the joint controls and the scene object search are on the right. On a narrow screen they are stacked in
the same order.

1. **Controls:** Only the simulation window shows the help for view, dragging, reset, show and hide, and the `C` collider switch. To the right of `CONTROLS` at the top left is `Sim … Hz`, the number of `env.step` calls completed per second over the last second or so. It shows `--` while sampling starts. The collider mode is not shown here. When started through `task_preview`, the bottom of `CONTROLS` shows the button `Open web panel` and the web address of this preview. The page does not repeat the shortcut table, the collider legend or the window help.
2. **Task name and instruction:** The top of the page shows the task ID and the round, then `task.name` as a large heading and `task.instruction` as text below it. If a translation exists, it follows the page language. Otherwise the original text stays. Do not use the instruction in place of the task name. Without an instruction, the text is left out. Task cards that are not loaded show only their configuration. Ordinary scenes keep the scene name and the randomization settings.
3. **Stages and success conditions:** Shows required and optional stages, the thresholds and hold requirement of each stage, the number of consecutive steps that satisfy it, its completion state and the final verdict. The exact rules can be expanded on the page. The progress score follows Arena's rules and is shown separately from the number of completed stages. Without rules, it says that no conditions are set.
4. **Randomization:** The window shows the sampling mode, the seed and a summary of the position ranges. The page lists X/Y (cm) and yaw (degrees) of the configured objects and their initial environment coordinates in this round (m). You can switch the main toggle or single position rules, and change the seed and the ranges. Discrete poses, appearance and lighting settings can be expanded. Applying validates a temporary copy and reloads it. Reset samples again with the current settings. Restore loads the source file. For permanent rule changes use `author-environment`.

**The preview has no time limit.** The [live check](../../../sharpa_d01/preview/preview_task.py) evaluates
[TaskSuccessWindow](../../../isaaclab_arena/tasks/task_success.py) continuously from the first completed control step.
There is no manual start, no countdown and no failure by timeout. Success stays until the reset. The `hold_s` of each
condition and `task.episode_length_s` of the task file are kept, and the formal evaluation and replay still use the
original time limit. The page shows the formal limit only as information about the rules.

Read `current`, `status`, `revision` and the `layout` overrides of this preview from `GET /api/state`, and the actual
progress from `preview` in `GET /api/joints`. To reset, send `POST /api/preview` with the current `revision` and
`"action": "reset"`. `POST /api/randomization` needs the current `revision` and a `randomization` object, with position
offsets in meters. Read the revision again after switching tasks.

## Web page

- `Physics` at the top (the physics backend) and `Physics (resets)` in the window switch between CPU and GPU. The switch ends the current simulation and restarts it with the same scene, applied randomization settings and image quality. The robot pose and the task progress are reset. Choosing the current backend does not restart. By API, send `POST /api/physics` with the current `revision` and `physics_solver` (`mujoco_cpu` or `mujoco_warp`). Wait until `status.code` in `GET /api/state` is `running`, then check `physics_solver` and an increasing `step` in `GET /api/joints`.
- `Rendering` at the top switches between Full (complete quality) and Performance (speed first). By API, send `POST /api/preview` with the current `revision`, `"action": "render_quality"` and `"quality": "full"` or `"performance"`. Wait until `pending_quality` in `GET /api/joints` is empty, then check `render_quality` and `quality_error`. The scene does not need to reload.
- The page is in English by default. The language switch at the top right changes between English and Chinese at any time. With several tasks, expand `Task library` to search. One click on a card shows the task, its rules and its objects. Only a double click or `Load in preview` switches the preview to it.
- In Grimo mode the first entry `ALL` is `full_room.json`. The dynamic objects of all tasks can move in it, so the simulation is clearly slower than with a single task.
- A switch stops the current preview, waits until it has released the GPU and starts the new task. This takes about 30–60 seconds, and there is no preview window on the desktop during that time.
- States: `starting`, `running` (ready), `switching`, `exited` (with the exit code and the log path).
- The API can also be called directly: `GET /api/state` reads the tasks and the state, and `POST /api/scene` with `{"path": "<task JSON file name>"}` switches.
- The robot starts from the Home pose (`sharpa_d01/robot/home.json`). `Joint control` extracts the visual meshes from the local D01 USD and shows them at the link poses measured in simulation. Once `3D LIVE` appears, click a body part, and the panel switches to its group and finds the joint. You can also use the six group buttons for torso, neck, left arm, right arm, left hand and right hand. If the browser does not support WebGL 2, the group buttons and sliders still work.
- Drag with the left button to rotate, use the wheel or two fingers to zoom, and drag with the right button or `Shift` to pan. The buttons at the top right expand, zoom and restore the page view, and `Esc` collapses it. Changing the page view does not move the robot or the simulation camera.
- Dragging a slider updates the target angle at once. During continuous input only the latest pending value of each joint is sent. Input fields and sliders use degrees and the controller's target limits. The measured angle turns yellow when it differs from the target by more than 3°. The robot keeps the speed limits of the Home task and can return home as a whole or by group. `Backspace` in the simulation window resets the scene and returns to Home.
- `GET /api/robot/mesh` returns the meshes grouped by link. `link_poses_w` in `GET /api/joints` gives the world pose `[x,y,z,qx,qy,qz,qw]` of each link by name. It is sampled together with the measured angles `positions`, at most 20 times per second. `preview.sim_hz` is the control step rate of the simulation. It is separate from the page refresh rate and the camera frame rate.
- Expand `Scene objects` to search dynamic, jointed and static objects by asset name.
- The page forwards the joint API to the preview subprocess (default port 8791, change it with `--joint_panel_port`):
  `GET /api/joints` reads, `POST /api/joints/targets` sends `{"positions": {"<joint name>": <radians>}}` (values
  outside the limits are clipped), and `POST /api/joints/home` returns home. It returns 503 while the preview is not
  ready.

Dynamic and static objects come directly from the task JSON. Only assets that are `enabled` and `visible` are listed,
without `background`. `rigid` and `articulation` are dynamic (the latter are marked "jointed", such as cabinet doors,
drawers, tongs and scissors). `static`, `kinematic` and `visual` are in the static list (`kinematic` can change its pose
at a reset but stays fixed under force). The names are the asset names in the JSON. When asked which objects can be
dragged, answer from this classification and not from their looks.

## Window controls

| Action | Effect |
|---|---|
| Click `Open web panel` | Opens the page of the current task in the system's default browser. The view and task progress stay. `demo` has no page, so the button is not shown there |
| Drag with the left button | Orbit around the look-at point |
| Drag with the right or middle button | Pan |
| Wheel | Zoom |
| `R` | Return to the view configured in the scene |
| Click CPU or GPU at `Physics (resets)` | Restarts the preview and resets the round. The applied randomization settings and the image quality stay. With `demo`, choose the backend by a start parameter |
| `Q` | Switches between Full and Performance quality. Also works when the panel is hidden |
| `H` | Shows or hides the whole panel at the top left |
| `C` | Cycles through the collider wireframes: off → objects (orange) and fixed furniture (blue) → also the robot (green). The wireframes are never occluded and are drawn only on the preview |
| `Ctrl` + drag with the right button | Pulls the dynamic object under the cursor with a spring force. Release to let go |
| `Backspace` | Resets the scene at the end of the current control step |

While dragging, a pull line from the grab point to the cursor target is drawn over the image, with the spring force in
N. It becomes redder as it approaches Newton's acceleration limit of 5 g. The value does not include the damping term.
The pull line is drawn only on the preview image and does not appear in robot cameras or recordings. Static objects
cannot be pulled. Jointed objects turn about their joint.

## Verify and deliver

- Check that the web address in `CONTROLS` matches the port the Task Preview server listens on, so that the joint port is not used by mistake. In the delivery, say that the page can be opened directly from the simulation window.
- When the preview is ready, confirm that `/api/state` is `running` with the right file and that `/api/joints` has joint readings and `preview`. Check the `C` hint and `Sim … Hz` in the OVRTX window, and the instruction, conditions and randomization ranges on the page. Confirm that the language switch, rotating and zooming the 3D view, and finding a joint by clicking a body part all work. When you drag a slider, check that the target angle does not jump back and that the measured angle and the 3D pose follow the simulation. After your own trial, restore the configuration the user asked for, reset to a new round, and keep the page and the window open. Give the link, the task and the controls.
- A started process does not mean that the user sees the image. When you need a screenshot to check, `xwd` can capture a GL window that has the keyboard focus as all white. Use `ffmpeg -f x11grab` on the screen area of the window instead.
- On `exited`, read the log named on the page (`/tmp/d01_task_preview_*/<task>.log`) and report the reason. Do not restart it again and again automatically.
- To stop, press Ctrl+C in the terminal that runs Task Preview. This also stops the preview process. Then confirm that no `sharpa_d01.examples.demo` process is left.
