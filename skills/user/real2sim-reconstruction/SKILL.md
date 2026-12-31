---
name: real2sim-reconstruction
description: Reconstruct interactive USD scenes and objects in Isaac Lab-Arena from real photos or video frames. Covers scale calibration, geometry, textures, objects that can be operated, colliders, joints, physics parameters and checks in simulation. After the reconstruction it opens a Task Preview window with D01 by default. Use for Real2Sim, for a new simulation of a real place, or to correct the collider shape, grasp space or opening and closing feel of an existing reconstruction. To define tasks and success conditions continue with author-environment.
---

# Reconstruct an interactive Arena scene from photos

Deliver reproducible modeling sources, a scene that loads, and the results of actual checks. Align the space and the
large pieces first, then refine the parts that hands touch. To fix only one object or the colliders of the whole scene,
keep the existing calibration, visuals, asset names, joint names and initial state, and rebuild only the affected parts.
Before you add or change an Arena environment, read [author-environment](../../developer/author-environment/SKILL.md).
When the user gives a goal, a task, success conditions or randomization requirements, hand the result to that skill as
described below. When only a reconstruction is requested, keep a scene that can be operated freely. Generate
trajectories and evaluate policies separately when needed.

## 1. Read the photos and determine the scale

- Look at the original images or key frames. Distinguish the camera view, the direction the robot faces and the current state of each mechanism. Compare several views and list the fixed parts, moving parts, objects that can be picked up and decorations. For each object record its support surface, the parts that can be operated and the occlusions. Place an object only once if it was moved between photos.
- Choose a stable origin on the floor and two horizontal axes. Prefer measured dimensions, depth or calibration data. Without measurements, use justified estimates of size, and state their source, the effect of the error and what still needs confirmation. For example, if you estimate the scale from a common counter height, state the assumed height and its error.
- Fit the perspective and camera pose of each viewpoint with vertical lines, cabinet gaps, counter edges and repeated units. Within one plane, you can rectify the perspective first and then take dimensions by proportion. Across depths, constrain with several views together, and do not compare the pixel widths of near and far objects directly. Verify with other views or with corners that were not used in the fit.
- Collect the shared dimensions, viewpoints, object poses and estimates in parameters that can be edited. Separate what is directly visible in the photos, what the user specified, what was derived by proportion and what was filled in behind occlusions. When the scale changes later, update joint anchors, colliders and mass estimates with it.

## 2. Model from the space down to the details

1. Look for reusable geometry, materials and mechanisms in the existing project and local assets. Build the floor, walls, counters and whole rows of furniture first. Check the outline, perspective, ceiling height, clearance and robot start from the original viewpoints. Then add door panels, interiors, shelves, handles and small objects.
2. Use the same dimensions and local coordinates for the visual mesh and the collider. Reproduce thickness, rounded edges, grooves and openings from the photos. Express highlights with material roughness and metalness, and do not bake shadows, reflections or foreground objects into the base color. Use local UVs from a suitable view for labels and textures. Check for stretching on the sides, seams, the color space and the look from other views.
3. Save changes in a generator that can be run again or in a scene override layer. Keep the new version apart from assets that older recordings depend on, and keep relative paths that can be traced. Keep original images, textures and generated models local and exclude them from commits as the repository rules require. Before sharing, check whether a texture file still contains a whole original photo.

## 3. Split objects into mechanisms that carry load

Divide rigid bodies by relative motion. Put the visuals and colliders that move with a link under that link. Fix the
base of fixed installations. Keep a free base for objects that can be carried.

| Interaction | Physical structure | What to check most |
| --- | --- | --- |
| Cabinet doors, fridge, microwave | A `RevoluteJoint` for the hinge at the door edge. Handles and door racks move with the door, and shelves stay in the body | Opening direction, axis position, swept space, and that objects can be put in when it is open |
| Drawers | A `PrismaticJoint` along the rail. The front, bottom, sides and stops move together | No derailing when pulled to the limit. With small objects inside, it carries them and closes again |
| Soap pumps, faucets | The pump head slides a short way along its rod and springs back. The lever turns about its real pivot | Press, release and press again. Check sliding of the bottle base and the rebound. The lever holds or returns as the real one does |
| Cups, containers and lids | The cup and its handle are one rigid body. A removable lid is separate, and a flip lid uses a hinge | Fingers pass through the handle, the container holds objects, and the lid comes off and goes back on. Describe screw constraints, water flow and similar as they are actually implemented |

- At the zero position, transform both local joint frames into the same world frame, and check the anchor, the axis and the positive direction of rotation. Set the limits and the default position from the real stops, and check left and right mirrored parts one by one. Passive mechanisms such as doors and drawers must be movable by external force. Set a return target and stiffness only for parts with a return mechanism.
- Prefer measured mass and contact data. When they are missing, estimate the mass from the material and the actual material volume, use the wall thickness for hollow parts, and check the center of mass and the inertia. Bind physics materials to contact surfaces. Distinguish static friction, dynamic friction and restitution from joint friction, damping and spring stiffness. Record values, units and the basis of each estimate, and check the values the backend actually uses.
- Adjust in this order: support and initial penetration, then mass distribution, joint limits and friction, and finally damping and return speed. Do not hide problems by locking the base, using extreme friction, disabling collisions globally or writing states every frame.

## 4. Fit colliders to the contact that is needed

- Use thin boxes for flat plates, cylinders for straight rods, and a few convex pieces for slopes and rounded edges. Split bent pipes and cup handles along their center line, and bottle shoulders where the radius changes. Build a cup wall from ring segments with a separate bottom. Build sinks, cabinets and drawers from pieces that enclose the cavity. A single convex hull closes the holes.
- Fit finger contact surfaces, support heights, the inside of handles, blades and narrow gaps first. Details without contact, such as small prints, can be left out. Do not let the visual mesh and the proxy shapes collide twice. Filter collisions locally, and only between adjacent parts that really need it.
- When the whole scene must be optimized, go through the scene list by category. Cover the fixed background, all moving links and loose objects, and use screenshots only to locate examples. Overlay the collider wireframes at runtime and check the front, the sides, the inside and the intermediate states between open and closed. Use the target finger or a probe of the same size to check holes, the space along counter edges, the clearance between racks and the openings of containers. Set tolerances from the actual gaps and object sizes. Do not raise the number of collider faces blindly across the scene.

## 5. Add to Arena and verify

In the D01 project, refer to the [scene configuration](../../../scene_builder/config.py) and the
[loader](../../../scene_builder/builder.py). New USDs normally use Z up, meters, kilograms and an explicit
`defaultPrim`. Check the unit conversion when you import existing assets. Limits of USD revolute joints are in degrees.
`initial_joint_positions` of D01 and runtime readings are in radians or meters. `q_E_O` and `q_E_B` in the scene are
`wxyz`.

- A separate asset uses a `usd_path` relative to the scene JSON. Use `static` for fixed colliders, `rigid` for a single free rigid body, `articulation` for objects with joints, and `visual` for pure decoration. Put the rigid body or `ArticulationRootAPI` on the asset root, and write the collision geometry into the USD.
- A USD of a whole room can be loaded as `background`. For embedded objects that must be accessed or reset on their own, reference them with `parent_id` and a `prim_path` relative to the default root of the parent asset. Do not instantiate them a second time. Check the floor, the lights, the robot start and the paths of opening doors, and keep the configuration and references of existing tasks.

From the repository root, replace the paths in the example with those of your output. First check the source USD with
the [read-only inspection script](scripts/inspect_usd.py), then load it with D01. For other Arena environments use the
entry point of that project.

```bash
.venv/bin/python skills/user/real2sim-reconstruction/scripts/inspect_usd.py path/to/scene.usdc --details
.venv/bin/python -m sharpa_d01.examples.demo --scene_config path/to/scene.json --num_envs 1 --viz none --steps 120
```

1. **Source file:** By default the script prints a JSON summary with the enabled colliders, physics materials, rigid bodies without colliders and broken joint references. `--details` adds source parameters such as the shape count, explicit mass and inertia of each rigid body, joint connections, local frames, limits and drives. Interpret the joint axis together with `localRot0/1`. `anchor_separation_m` is the distance between the two anchors in the default pose, and it can be nonzero when a slide is already open. Missing values may be filled in from the density or by the backend. Then check the effective configuration and the solver shapes after loading.
2. **Appearance:** Compare the simulation with the reference images from the real viewpoints, overall and in detail. Also look at the open state for areas behind doors and inside cabinets. When a formal layout acceptance is needed, use [report-scene-layout-acceptance](../report-scene-layout-acceptance/SKILL.md).
3. **Physics:** After loading, reset and let the scene rest. Measure drift, floating, penetration and jitter. With bounded external forces, torques or real contact, open, stop, release and close each mechanism, and repeat. Record the actual travel, the return error, the base displacement and unexpected contacts. Drop objects on support surfaces, and check the grasp channels and that contents move along. Reset again and check root poses, joint positions and velocities. The demo above checks only loading and running. Do the contact tests separately.

## 6. Hand the scene over to a task

- Pass these to [author-environment](../../developer/author-environment/SKILL.md): the base scene JSON, the referenced USDs, asset names and prim paths, and the joints that can be operated with their units, directions, zero positions, effective travel and contact test results. Also give the robot start, the reachable area, the support surfaces of the objects and suitable sampling ranges. Reuse the reconstructed parts directly.
- For example, a pressing task can use the measured displacement of a sliding joint. That skill then generates a separate task JSON with the instruction, the order of press and rebound, thresholds, times and the random position ranges. Keep the original scene so that other tasks can share it.
- When both a reconstruction and a task are requested, `author-environment` opens the final task preview after the task is verified. Skip the intermediate window, so that two instances do not use the same GPU. For a scene without a task, go directly to the next section.

## 7. Open the D01 Task Preview after the reconstruction

After a reconstruction or revision is finished and verified, start the command below in the user's desktop terminal by
default, as described in [preview-d01-tasks](../preview-d01-tasks/SKILL.md). Keep the window open for the user. Pass the
scene JSON of this delivery. It loads even without a `task`. The checks without a window above do not replace this step.

```bash
.venv/bin/python -m sharpa_d01.preview.task_preview --scene_config path/to/scene.json
```

- Set the `robot` start and `viewer.eye` and `viewer.lookat` in the reconstructed scene, so that the first frame shows both D01 and the work area. Leave space for doors and drawers to move. The robot starts from the Home pose. Before the preview, check for existing instances. Reuse a window that has the same version loaded, so that you do not use the GPU twice or interrupt someone else's session.
- Wait until `/api/state` shows this JSON with the state `running`. Open the page and confirm that `/api/joints` returns the joints and `preview`. Verify that D01 and the target scene are both visible in the OVRTX window on the desktop. If something blocks the view, correct the camera and check again. With a task, also check the instruction, stages, success conditions and randomization ranges.
- In the delivery give the current scene, the link to the joint panel, how to generate and recheck the scene, the objects that can be operated and the results of the checks. Mention `C` to switch the collider wireframes, `Ctrl` + right-button drag to apply force, `Backspace` to reset, and `Ctrl+C` in the preview terminal to stop. Drawers can be pulled from an oblique side, and doors far from the hinge.
- If the user asks for files only, for a run without a window or for another robot, follow that request. If there is no graphical desktop or the start fails, give the reason, the checks that were done and a command that reproduces the problem. Distinguish external force tests, posed scenes and actual robot operation, and name the estimated items and the parts that were not verified.
