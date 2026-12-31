---
name: explore-d01-agent-policy
description: Explore a Grimo24 D01 task with RAX or ASPIRE and freeze a program for Arena. Use for native agent development or resuming an interrupted exploration. For an existing frozen program use evaluate-d01-agent-policy.
---

# Explore a D01 agent policy

Example request: “Explore T21 with ASPIRE on mobile_stereo for six accounted hours and stop at freeze.”

1. Confirm the task (T01–T24), method, track, time limit (six hours unless agreed otherwise), model, authorized account, GPU host and unique run ID. Obtain approval before provisioning or starting a paid run if not already given. Keep formal results out of the inputs.
   For RAX or ASPIRE with fingertip input, set `TRACK=mobile_stereo_tactile`. Use live force and deform3 observations only, with no experience file. Check ten force readings under `tactile` alongside `state`. For ASPIRE, read per-finger maps from `get_observation()['tactile_deform3']`. For interactive RAX, check the deformation PNG and tile order. Keep sensor fields out of action targets.
2. Read the [runtime guide](../../../sharpa_bench/agents/README.md). On the GPU host check Arena setup, assets, Linux bubblewrap and user namespaces. From the Arena checkout build the shared agent environment with `.venv/bin/python -m sharpa_bench.launch env "$METHOD"` if missing. Set `PROJECT` to the resulting directory's `project` child. Check the pinned upstream sources and dependencies for the selected track. For stereo set the guide's FastStereo variables in the GPU host's non-interactive shell, because exploration starts over SSH. Verify FastStereo GPU inference there, ASPIRE's SAM3 service when used, and the requested tool settings.
3. From the authorized machine check SSH access to the GPU host. Use the same Arena revision. Set `ACCOUNT` to the signed-in Codex email or username. Never request keys. Use `--model-host HOST` for a separate model host or `--auth device` for device login. The model host also needs SSH access to the GPU host.
4. Run from the repository root. All path arguments refer to absolute paths on the GPU host. `--rounds` counts interactive episodes and rehearsals for RAX and candidates per generation for ASPIRE.

```bash
case "$METHOD" in
  rax) options=(--rounds 200) ;;
  aspire) options=(--rounds 8 --generations 5 --parallel-per-gpu 4) ;;
  *) echo "Choose rax or aspire" >&2; exit 1 ;;
esac
.venv/bin/python -m sharpa_bench.launch explore "$METHOD" --task "$TASK" --track "$TRACK" \
  --execution-host "$GPU_HOST" --remote-arena "$ARENA" --remote-env "$PROJECT" \
  --remote-root "$RUN_ROOT" --version "$VERSION" --run-id "$RUN_ID" \
  --model "$MODEL" --token-source "$ACCOUNT" --budget-hours 6 --accounted-budget \
  "${options[@]}" --explore-only
```

   **Model.** The Grimo24 reference runs use `MODEL=gpt-6.3-astra` with `xhigh` reasoning effort, `TRACK=mobile_stereo`, cuRobo enabled and the options above. Effort has no flag. The launcher sets `xhigh` for `gpt-6.2-astra` and `gpt-6.3-astra`. For any other model it sets nothing, and the Codex configuration of the model host applies. Check that setting before the run. `campaign.json` records `model` and, when the launcher sets it, `reasoning_effort`. Use the same model on resume.

   **Time limit.** Each run stops after six hours, set by `--budget-hours 6 --accounted-budget`. Pass both flags. A versioned run fails without `--budget-hours`, and without `--accounted-budget` the limit is elapsed wall time.
   - The clock adds model time and simulated time, summed over parallel trials. Tool waits, simulator startup and slow simulation are not charged, so a run can take more than six hours of wall time.
   - At the limit, development stops. ASPIRE freezes the best program that already succeeded in development and passes the provenance review. RAX freezes its submission or its latest successful rehearsal. Without such a program, `outcome.json` records `no_submission` with reason `budget_expired`.
   - `--resume` continues the same clock and adds no time. Use another limit only when the user asks, and state it with the results.

   cuRobo is off by default, even on a configured host. Only when requested on `mobile_stereo` or `mobile_stereo_tactile`, append `--enable-curobo` to the example and verify the exported robot files under `ARENA_CUROBO_HOME` and the planning interpreter in the GPU host's non-interactive shell. Keep the same flag on resume. Automatic evaluation inherits the choice.

5. Monitor only development receipts. Let RAX register, rehearse and submit or ASPIRE run Fix Loop, EvoSearch and review. Allow only public observations, calibration and enabled policy tools. Never feed simulation state, replay trajectories or held-out scores to the agent.
6. Under `$RUN_ROOT/experiments/$VERSION/$RUN_ID` check `selection.json` against `artifact.json` and the SHA-256 of `controller.py` (RAX) or `code.py` (ASPIRE). Verify that `artifact.json` records the requested boolean `curobo` setting. Report the task, method, track, model, reasoning effort, artifact directory, tool settings and digest. For blocked or no submission report the reason. For an interruption verify the old process has stopped and repeat the identical command with `--resume`. If the launcher reports `Run already claimed`, the `owner.json` in the directory it names gives the host and PID of the old run. Delete that directory only after confirming that process is gone. Start formal scoring only when requested, with [evaluate-d01-agent-policy](../evaluate-d01-agent-policy/SKILL.md). It also says where to download the textures of condition C.
7. Report development time, tokens and estimated cost for every finished run, including blocked runs and runs without a submission.
   - **Time (h):** `freeze_budget_seconds` in `selection.json` divided by 3,600. Say whether the agent submitted the program or it was selected when development closed (`handoff_reason` or `budget_handoff` in `selection.json`). Without a frozen program, report no freeze time and give the time used from `budget.json` (`model_seconds` plus `simulation_seconds`).
   - **Tokens (M):** sum `usage` over all stages in `model_usage.jsonl`, and add calls found only in `model_usage_client.json`, matched by call ID. Report uncached input (`input_tokens` minus `cached_input_tokens`), cached input and output separately.
   - **Cost (USD):** multiply the three sums by the model's current API prices per million tokens and add them before rounding. State the prices with the result. The Grimo24 reference results use `gpt-6.3-astra` at $8 for uncached input, $0.40 for cached input and $40 for output.
   - Count calls without `usage` and report them as missing. Never treat them as zero. The token and cost totals are then lower bounds.
