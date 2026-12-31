---
name: report-scene-layout-acceptance
description: Align D01 task-scene layouts to user-provided real photos or video frames, then report matched simulator captures for each task. Use for object counts, placement, robot-facing directions, fixture interiors, and related layout checks.
---

# Report scene layout acceptance

## Read the real reference

- Map each photo or video frame to the task ID and the phase it shows. Identify the operator side, camera side, and stable landmarks before interpreting left/right or an arrow. Write down the initial layout separately from states that occur during the task.
- Check the target asset, quantity, support surface, orientation, relative spacing and nearby props. For a cabinet, drawer or fridge, check the initial door state, compartment, shelf and hidden contents. Use a second reference view when the first leaves a requirement ambiguous. Mark uncovered details for review.

## Update and check the scene

- Follow [author-environment](../../developer/author-environment/SKILL.md). Locate the effective task JSON, resolve source USD poses and collision shapes, and prefer task-local overrides. Preserve the task’s randomization and interaction physics unless the layout calls for a change. Check support heights and clearances across sampled offsets, including furniture near the robot’s start and the door sweep.
- Review simulation visibility, evaluation scenery (`visible_in_replay`) and collision separately. Keep setup objects visible where the real setup requires them. Confirm a visually correct render against the effective scene configuration and physics.
- Capture robot-camera frames with `sharpa_d01.interface.local.open_agent(..., enable_cameras=True)` and `agent.get_images()`, or use the third-person view of [Task Preview](../preview-d01-tasks/SKILL.md). Pair each screenshot with its reference by task ID, camera ID, seed and simulation step. Use the same pose, crop and scale within a pair. A reference-side inspection camera may supplement a robot-eye view. Label it explicitly.
- Show the normal initial closed state and an opened inspection state when a fixture hides task contents or a destination shelf. Use actual simulator captures for both states. Disclose scripted hinge, drawer, robot or object movements and provide a close view when the opened geometry still occludes the target. Keep the inspection pose out of the task’s reset configuration.

## Deliver one review page

- Follow the single-page structure in [report-randomization-acceptance](../report-randomization-acceptance/SKILL.md). Write it in English when the user has not specified another format. Put the acceptance table first, then one section per task in ID order, and the combined video at the end when requested.
- Give each task its real reference, an aligned layout figure, a labeled short video when available, and traceable observations. A standard four-image figure uses **real reference / simulation** as columns and two views or phases as rows. Label annotations, open-fixture states and evidence from separate runs. Show the seed and simulation step for each row.
- Use current measurements for reported resets, drift, contact and joint state. Link older distributions only with their original configuration and scope. Keep photo alignment, reset validity, motion checks and full task success distinct. Use a review status for mismatches or missing evidence.
- Before delivery, open the page in every language it has, verify each task’s real reference and simulator frames, and play representative clips and the combined video. Confirm task ordering, image readability and in-page links. Deliver the report entry together with its media.
