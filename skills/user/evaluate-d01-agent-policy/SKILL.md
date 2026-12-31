---
name: evaluate-d01-agent-policy
description: Evaluate or resume scoring a frozen RAX or ASPIRE D01 program with Arena PolicyServer on Grimo24 conditions A, B and C. The simulation pauses while the program computes by default and can optionally keep running. Use for held-out success rates, stage scores and episode reports without model calls or exploration.
---

# Evaluate a frozen D01 agent policy

Example request: “Evaluate this frozen T21 RAX artifact on all 150 A/B/C episodes and report stage scores.”

1. Obtain the selected artifact directory and trusted SHA-256 from the exploration handoff, or a leaderboard program and its SHA-256 in `MANIFEST.json` from the `programs/` folder of [GrimoArena-assets](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena-assets). Reject blocked or missing submissions. Check `artifact.json` for the intended task, track, method and upstream revision. Verify the digest of `controller.py` for RAX or `code.py` for ASPIRE. Keep the program unchanged. To download the leaderboard programs (3 MB) and the HDR and floor textures of condition C (about 100 MB) to the evaluation host:

   ```bash
   uvx hf download Sharpa-Robotics/GrimoArena-assets --repo-type dataset \
     --include "programs/*" --include "evaluation/*" --local-dir "$DOWNLOADS"
   HDR=$DOWNLOADS/evaluation/hdr FLOORS=$DOWNLOADS/evaluation/floors
   ```

   Each entry of `$DOWNLOADS/programs/MANIFEST.json` names the artifact directory, its task, its method and its SHA-256.
   For a RAX or ASPIRE `mobile_stereo_tactile` manifest, retain that track. Check that Arena enables tactile sensing and supplies all ten force readings and deformation maps. Do not substitute a non-tactile track.
2. Use the [runtime guide](../../../sharpa_bench/agents/README.md) on the approved GPU host. Verify Arena, the Grimo24 HDR and floor assets for C, bubblewrap and the same tool settings used for development, including optional cuRobo. For stereo tracks set the guide's FastStereo variables in the shell that runs the evaluation, and start the SAM3 service if an ASPIRE program calls `segment_text`. If needed build the shared runtime with `.venv/bin/python -m sharpa_bench.launch env "$METHOD"`. Use its `project` child for `PROJECT`. No model login is needed. Confirm resource use before starting if not already authorized.
3. From the Arena repository root run with a new output directory. Use the package reset pose by default or pass the same `--robot-config` JSON as Direct-RUA. The command starts the method's PolicyServer and uses the Arena evaluator with the frozen method, task and track.

```bash
.venv/bin/python -m sharpa_bench.launch evaluate-agent \
  --artifact "$ARTIFACT" --sha256 "$DIGEST" --env-dir "$PROJECT" \
  --hdr-dir "$HDR" --floor-dir "$FLOORS" --out "$OUTPUT"
```

   New evaluations default to A,B,C with 50 layouts per condition and a maximum of five environments per Arena run. For a diagnostic subset, append e.g. `--conditions A,B --layouts 3 --num-envs 2` (six episodes, at most two environments). `--layouts` accepts 1–50. Only C requires `--hdr-dir` and `--floor-dir`. Keep complete Grimo variant generation and let the launcher select the requested layouts. Smaller batches at variant boundaries are expected.

   Choose how compute time counts. Use the paused version unless the user asks for a running simulation. Do not ask.

   | | Paused (default) | Unpaused (optional) |
   | --- | --- | --- |
   | Flag | none | `--dynamic-latency` |
   | While the program computes | The simulation stops. | The simulation runs on for the measured time. The robot holds its joint targets with the base stopped. |
   | Time limit | 1.5 times the longest recording | 3 times the longest recording, waiting included. An episode also times out after 1.5 times that length without a new stage. |

   Run the unpaused version on an idle GPU host, because it measures the real compute time. Use a separate `--out` and the same flag on resume. For a comparison, keep the conditions, layouts and reset pose of the paused run.

   Read the boolean `curobo` in `artifact.json`. For `false`, omit `--enable-curobo` even on a configured host. For `true`, verify `mobile_stereo` or `mobile_stereo_tactile`, the exported robot files under `ARENA_CUROBO_HOME` and the planning interpreter, then append `--enable-curobo`. Use the same setting on resume. Stop on a missing or conflicting setting and obtain the original manifest. Never edit it to bypass the check.

4. For infrastructure interruption, check the old worker has stopped. Keep the same scope, environment count and reset pose. Repeat the same command with `--resume` to reuse completed batches. If the launcher reports `Run already claimed`, the `owner.json` in the directory it names gives the host and PID of the old run. Delete that directory only after confirming that process is gone. A program that raises, exits or needs more than 90 s for an action does not stop the evaluation: the robot holds its last targets, the episode is scored as it ends, and `evaluation/policy.log` records it. An evaluation that stops with an error has another cause, such as a missing FastStereo or SAM3 service. Never retry scored failures to improve results or return test feedback to exploration.
5. Check `outcome.json` for the selected digest. Inspect `evaluation/report/episodes.json`, `summary.json` and `report.md`. Require exactly the requested conditions and one valid score for each layout from 0 to N−1 in every condition. Label shortened runs as diagnostics. State whether the simulation was paused or unpaused. Report success counts, rates and Arena stage scores per condition, timeouts and the report path. Never merge paused and unpaused results. Keep incomplete or invalid runs clearly identified.
