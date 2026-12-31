---
name: visualize-d01-recording
description: Convert one D01 teleoperation recording (the raw capture trace.hdf5 or the replay export recording.hdf5) to a rerun recording and open it. One time axis holds the 3D robot replay with the room, the manipulated objects and an orange translucent ghost of the action targets, touch (3D force arrows at the fingertips, close-ups that follow the hands, a colored image of the ten fingertip deformations and force curves per finger), the head stereo and wrist cameras (replay exports only), state and action curves of all joints, and the base velocity. Use to inspect dataset trajectories and teleoperation quality without running a policy. To compare a policy with the ground truth use visualize-d01-policy-vs-gt.
---

# Visualize a D01 recording

This only reads the recording file. It does not start the simulation and needs no GPU or policy server. One recording
gives one `.rrd`, and everything in it is recorded data. For a replay export, the 3D poses come from the simulation
trajectory `simulation/trajectory/demo_0`, the curves from `state/*` and `action/*`, the images are the recorded JPEGs,
and touch comes from `force` and `deform` in `observation/tactile/<side>/<finger>/`. For a raw capture, the 3D poses and
joint curves come from `states` and `actions` in `data/demo_0`, and joints are assigned to body parts by name prefix.
Touch comes from `force6d` and `image` in `physics/tactile`, and the base velocity is the root velocity transformed into
the robot frame.

## Inputs

| Item | Description |
|---|---|
| Session directory | Session directory of a capture or a replay export, `YYYY-MM-DD_HH-MM-SS-xxxxxxxx/`, with `trace.hdf5` (raw capture) or `recording.hdf5` (replay export). If both exist, `recording.hdf5` is used. A file path also works |
| Requirements | A replay export needs the root attribute `complete=1`. A raw capture needs `status` `complete` in its manifest. Otherwise the script fails. A raw capture has robot and object states, actions and touch of the ten fingers but no camera images, so its rerun recording has no camera views. To see the cameras, use the `recording.hdf5` of the replay export (every session of the public dataset has it) |
| Task ID | `task.id` of `meta.json` in the same directory. Without `meta.json`, `simulation/manifest_json` in the file is used. Without either, `unknown` is shown |
| Scene assets | The room and object USDs use the absolute paths stored in the recording, mapped to the current checkout from the last `sharpa_d01/` or `projects/` on. The robot is always `sharpa_d01/assets/d01_robot.usdc`, and the fingertip sensor frames come from `sharpa_d01/tactile/tactile_config.json` |

If no recording is on disk, download one session of the
[public data](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena) (100–500 MB each). The manifest of a task
lists its sessions:

```bash
uvx hf download Sharpa-Robotics/GrimoArena --repo-type dataset --include "T01_*/manifest.json" --local-dir <data directory>
.venv/bin/python -c "import json, sys; print(*json.load(open(sys.argv[1]))['train'][:5], sep='\n')" <data directory>/T01_*/manifest.json
uvx hf download Sharpa-Robotics/GrimoArena --repo-type dataset --include "T01_*/<session>/*" --local-dir <data directory>
```

If the user gives only a task ID or a date, list the candidates with `find <directory> -name recording.hdf5`, and
confirm which one to convert first.

## Steps

1. **Generate the rerun recording.** Run from the repository root with Arena's `.venv`. It needs rerun, h5py, usd-core (`pxr`), fast_simplification, scipy and Pillow, but not Isaac Sim:

   ```bash
   systemd-run --user --scope -p MemoryMax=8G \
     .venv/bin/python -I skills/user/visualize-d01-recording/scripts/h5_to_rerun.py \
     <session directory, trace.hdf5 or recording.hdf5> <dir>/<task>_<session>.rrd
   ```

   - A replay export of T01 with 1460 rows (48.6 s) takes about 11 s and at most about 2.4 GB of memory, and gives a 413 MB file. A raw capture of T04 with 1647 rows (54.9 s) takes about 7 s and gives a 91 MB file. Camera JPEGs are written unchanged without encoding them again, so the `.rrd` is about as large as `recording.hdf5`. Touch deformation images are decoded and joined into one small image.
   - Write the `.rrd` to a local temporary directory or to the place the user names. Do not write it into the repository or back into the data directory.
   - The last line of the output gives the task, the number of rows, the duration, the file size and the time taken.
   - `room not drawn` or `object not drawn` means that the current checkout has no USD of the room or object used in the recording. This is common for recordings of an older version of a scene. That geometry is skipped, and the robot, cameras and curves are still generated.
   - `robot joints not in the recording stay at zero` means that the robot USD has joints that the recording does not have. They stay at zero in 3D.
   - `fingertip force not drawn` or `fingertip forces not drawn` means that the fingertip is missing in `tactile_config.json` or in the robot USD of the current checkout. That finger gets no 3D force arrow. The deformation image and force curves are still generated.

2. **Open it.** Run on a machine with a display:

   ```bash
   .venv/bin/rerun --memory-limit 8GB --bind 127.0.0.1 <dir>/<task>_<session>.rrd
   ```

   - When rerun reaches `--memory-limit`, it drops the oldest data, and cameras turn black or parts of the time axis are empty. A T04 recording with 1636 rows (54.5 s) already drops data at 5 GB and is fine at 8 GB. Adjust it to the memory of the machine when you open several recordings at once.
   - With `--bind 127.0.0.1` the viewer's gRPC port listens only on the local machine.
   - If the user needs to see the window, run it in one of the user's terminal tabs.

## What the views show

The time axis `time` is in seconds. For a replay export it starts at the arm state of the first row. For a raw capture
it starts at the initial boundary and follows the control step (30 Hz). Cameras and touch are aligned by their own
timestamps. The 3D view and the joint curves have one row per control step (30 Hz).

- **robot 3D:** On the left are the robot, the room, the manipulated objects and the fingertip force arrows. The robot follows all recorded joints and the recorded base pose. Objects move by their recorded poses, and each has its own color. Walls, ceiling, windows, curtains and lights are not drawn, so that the inside is visible. On the right are the head stereo image (left | right), the wrist cameras and the deformation image of the ten fingers. A raw capture has no cameras, so the right side shows the deformation image and the force norms.
- **tactile:**
  - The two panels at the top left are 3D close-ups that follow the left and right hand, in the frame of the hand. They look toward the fingers from the little-finger side, slightly toward the back of the hand. A held object is behind the fingers and does not hide the arrows. The deformation image of the ten fingers is on the right.
  - When the force on a fingertip exceeds 0.3 N, a colored ball and an arrow appear at it. The recorded force is the force of the touched object on the finger. The arrow therefore starts at the center of the fingertip, points away from the contact surface and comes out at the back of the finger. Its length is 3 cm × √(force/N), about 3 cm at 1 N and about 15 cm at 25 N. The color goes from yellow to red and is fully red at 20 N.
  - In the deformation image the left hand is in the upper row and the right hand in the lower row, each from thumb to little finger. It uses the inferno color map with a display range of 0–100. It shows geometric deformation without a force calibration, so do not read it as force.
  - The bottom left shows the force norms of the ten fingers, with cool colors for the left hand and warm colors for the right hand. The bottom right has one panel per finger with fx, fy and fz in N, in the frame of the fingertip sensor. Torque is not drawn when it is all zero (the simulation does not model torque).
- **robot vs action:** The robot with an orange translucent ghost of the action targets. The 66 moving joints (both arms, both hands, torso and neck) are at their commanded positions on the measured base. The parts of the wheeled base are not drawn, and the meshes are simplified to about 15%. The two curves on the right are the max |action − state| of each body part and the largest change of the action per frame (rad). Use them to find tracking lag and jumps in the action.
- **overview:** The three cameras (replay exports only), the two summary curves above, the deformation image and force norms of the ten fingers, and vx, vy and vtheta of the base (state in blue, action in orange).
- **Joint tabs:** left arm, right arm, torso+neck, left hand, right hand, with one panel per joint, state in blue and action in orange (rad).

The default 3D view is above and in front of the robot on its left and looks at the hands. The entity list on the left,
the selection panel on the right and the time panel at the bottom are collapsed. Expand them from the edges of the
window when needed.

## Delivery

Report to the user:

- Session name and task
- Number of rows and duration
- Skipped room or objects, if any
- Absolute path of the rrd file and the command to open it

Also state that the views show only recorded data and no policy output. To see how a policy differs from the ground
truth, use [visualize-d01-policy-vs-gt](../visualize-d01-policy-vs-gt/SKILL.md).
