---
name: report-randomization-acceptance
description: Build or review a task-level acceptance report for simulation randomization using recorded resets, configured ranges, and matching simulator captures. Use for randomization acceptance tables, sample distribution charts, aligned task videos, and an optional combined montage.
---

# Report randomization acceptance

## Start from the recorded evidence

- Read the task IDs and names, effective configuration, reset records, and capture index for this run. Use each task's recorded sample count, seed, bounds, units, coordinate frame, and validation thresholds. Record the test window and what the run exercised.
- Join captures to records by task and reset ID. Include the environment ID if reset IDs can repeat across environments. Compare recorded values and discrete choices when capture metadata includes them. For matching chart and video highlights, choose real resets that make the variations visible and cover meaningful discrete choices where available. Keep stable labels such as A–D, the same colors, and the same reset IDs across the chart and video.
- Preserve the original records and capture provenance so the sample values and seeds can be checked later. Identify missing records or footage in the report. Label cutaway cameras, inspection lighting, and other display aids that could be mistaken for part of the environment.

## Build one review page

1. Title the page and browser tab **Randomization Acceptance Report** by default. Put the acceptance table first. Give each task a row with the randomization requirement, observed result and sample count, and applicable validation results. Include drift and contact or Home results only when measured, with the units and thresholds used for the run.
2. Give each task one paired video and distribution figure. Use the full set of observed samples for the distribution. For each randomized quantity, show the observed values and effective bounds. For discrete options, show observed counts and the denominator. Show linked placements through their parent or option when they have no independent draw. Mark the selected video samples on the figure.
3. Keep navigation within the page. Place the combined video at the end when requested and keep task order and sample labels consistent with the individual views. Put supporting detail inline or behind a small disclosure when it would interrupt the review.
4. Write the page in English unless the user specifies a different language or format. If the user asks for two languages, add a visible language switch and translate the table, charts, scope notes, video captions and posters, and montage together. Use editable captions or recompose overlays from the same captured frames. Both languages use the same task and reset IDs, sample labels, values, and acceptance decisions. Keep the reader at the current task when switching.

## Report automatic reset retries when measured

- Use issued Reset/Home requests as the denominator for both eventual completion and first-try pass rates. Show the numerators and denominators in the acceptance table. Count collision-discarded draws as retries, and report their count, total draws, and the maximum retries in one request. Preserve any distinct settling or single-trial results with their original thresholds.
- Plot the initial robot poses of all draws against the configured bounds. Distinguish retained draws and discarded draws by the first reported contact object. Link selected points to matching simulator replays, and provide the draw ID, initial pose, contact pair, and detection step for each discarded draw.
- When capturing a representative collision, match the recorded pose and collision pair. Use views that show both colliders, and mark the measured contact point when available. Describe the contact monitor's threshold and exclusions, and distinguish contacts reported in the first control step from those reported later during Home.

## Verify before delivering

- Compare table counts, chart data, selected reset IDs, and outcomes against the records. Keep reset validity, settling, Home reached, contact checks, and full task completion as separate observations. Qualify the scope and unresolved checks. A finite sample shows observed coverage, while a distribution claim requires separate evidence.
- For retry results, reconcile every issued request with its draws and terminal outcome. Verify that plotted and captured collisions link back to the recorded draw and contact pair.
- Open the final entry page and verify the default language and the switch in both directions. Check that the table, all figures and captions, and local media load in both languages. Play representative task video and montage segments. Verify label readability and the order of cases. Deliver one report entry with its media files in their linked layout.
