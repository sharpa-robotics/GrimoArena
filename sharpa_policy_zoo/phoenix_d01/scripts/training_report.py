# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read-only all-rank Phoenix metrics, with exact input snapshots and CPU plots.

Never starts training. Update durations exclude model loading, checkpoint I/O
and barriers outside the timed trainer region; they are not phase wall time.
"""

import argparse
import gzip
import hashlib
import json
import math
import statistics
import time
from pathlib import Path


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def capture_run(run):
    run = Path(run)
    recipe_raw = (run / "recipe.json").read_bytes()
    recipe = json.loads(recipe_raw)
    world = recipe["world_size"]
    expected = {f"metrics_rank_{rank}.jsonl" for rank in range(world)}
    if {p.name for p in run.glob("metrics_rank_*.jsonl")} != expected:
        raise ValueError("Need exactly the recipe's rank logs; no rank0-only fallback")
    ranks, files = {}, {}
    for rank in range(world):
        name = f"metrics_rank_{rank}.jsonl"
        raw = (run / name).read_bytes()
        end = raw.rfind(b"\n") + 1
        complete = raw[:end]
        ranks[str(rank)] = complete.decode("utf-8")
        files[name] = dict(sha256=digest(complete), complete_bytes=end, ignored_live_tail_bytes=len(raw) - end)
    if (run / "recipe.json").read_bytes() != recipe_raw:
        raise ValueError("Recipe changed during observation")
    ready = run / "TRAINING_READY.json"
    return dict(
        schema="phoenix.all_rank_metric_snapshot.v1",
        captured_at=time.time(),
        source_run=str(run.resolve()),
        recipe_json=recipe_raw.decode("utf-8"),
        recipe_sha256=digest(recipe_raw),
        rank_jsonl=ranks,
        files=files,
        training_ready=json.loads(ready.read_text()) if ready.exists() else None,
    )


def summarize(snapshot):
    recipe = json.loads(snapshot["recipe_json"])
    if digest(snapshot["recipe_json"].encode()) != snapshot["recipe_sha256"]:
        raise ValueError("Snapshot recipe checksum mismatch")
    for key in ("world_size", "micro_batch", "accumulation", "epochs", "train_windows"):
        if type(recipe[key]) is not int or recipe[key] < 1:
            raise ValueError(f"Invalid recipe geometry: {key}")
    world = recipe["world_size"]
    batch = world * recipe["micro_batch"] * recipe["accumulation"]
    updates = math.ceil(recipe["train_windows"] / batch)
    total = updates * recipe["epochs"]
    if set(snapshot["rank_jsonl"]) != {str(i) for i in range(world)}:
        raise ValueError("Snapshot is missing a rank")
    all_rows = []
    for rank in range(world):
        raw = snapshot["rank_jsonl"][str(rank)].encode()
        if digest(raw) != snapshot["files"][f"metrics_rank_{rank}.jsonl"]["sha256"]:
            raise ValueError("Snapshot rank checksum mismatch")
        rows = [json.loads(line) for line in raw.splitlines()]
        if not rows:
            raise ValueError("Wait for every rank's first complete metric")
        first = rows[0]["step"]
        if first != 1 and first != (snapshot.get("training_ready") or {}).get("resumed_step", -1) + 1:
            raise ValueError("History does not begin at1 or a recorded resume boundary")
        for offset, row in enumerate(rows):
            step = first + offset
            if row["step"] != step or not 1 <= step <= total:
                raise ValueError("Duplicate, missing, reordered or out-of-range optimizer step")
            if (
                row["loss_scope"] != "rank_mean_over_accumulation"
                or not math.isclose(row["epoch"], step / updates, abs_tol=1e-12)
                or row["global_samples"] != step * batch
            ):
                raise ValueError("Metrics do not match the recipe's sample/epoch semantics")
            numbers = [
                row["loss"],
                row["seconds"],
                row["global_grad_norm"],
                row["peak_allocated_bytes"],
                *row["metrics"].values(),
                *row["lr"],
            ]
            if not all(math.isfinite(x) for x in numbers):
                raise ValueError("Nonfinite training metric")
            if row["seconds"] <= 0 or row["global_grad_norm"] <= 0:
                raise ValueError("Invalid update timing/gradient norm")
        all_rows.append(rows)
    start = all_rows[0][0]["step"]
    if any(rows[0]["step"] != start for rows in all_rows):
        raise ValueError("Ranks begin at different optimizer steps")
    count = min(map(len, all_rows))
    common = []
    for offset in range(count):
        rows = [r[offset] for r in all_rows]
        keys = set(rows[0]["metrics"])
        if any(set(r["metrics"]) != keys or r["lr"] != rows[0]["lr"] for r in rows):
            raise ValueError("Ranks disagree on component keys or learning rate")
        common.append(
            dict(
                step=rows[0]["step"],
                epoch=rows[0]["epoch"],
                loss=statistics.fmean(r["loss"] for r in rows),
                metrics={k: statistics.fmean(r["metrics"][k] for r in rows) for k in sorted(keys)},
                lr=rows[0]["lr"],
                update_seconds_max=max(r["seconds"] for r in rows),
                global_grad_norm_min=min(r["global_grad_norm"] for r in rows),
                global_grad_norm_max=max(r["global_grad_norm"] for r in rows),
                peak_allocated_bytes_max=max(r["peak_allocated_bytes"] for r in rows),
            )
        )
    epochs = []
    for epoch in range(1, recipe["epochs"] + 1):
        rows = [r for r in common if (r["step"] - 1) // updates == epoch - 1]
        if len(rows) != updates:
            continue
        keys = set(rows[0]["metrics"])
        if any(set(r["metrics"]) != keys for r in rows):
            raise ValueError("Loss component membership changed within an epoch")
        epochs.append(
            dict(
                epoch=epoch,
                updates=updates,
                processed_samples=updates * batch,
                unique_windows=recipe["train_windows"],
                repeated_windows=updates * batch - recipe["train_windows"],
                loss=statistics.fmean(r["loss"] for r in rows),
                metrics={k: statistics.fmean(r["metrics"][k] for r in rows) for k in sorted(keys)},
            )
        )
    steady = common[4:][-100:]
    seconds = statistics.fmean(r["update_seconds_max"] for r in steady) if steady else None
    return dict(
        schema="phoenix.all_rank_training_report.v1",
        captured_at=snapshot["captured_at"],
        source_run=snapshot["source_run"],
        recipe_sha256=snapshot["recipe_sha256"],
        purpose=recipe.get("purpose", "formal_training"),
        world_size=world,
        global_batch=batch,
        updates_per_epoch=updates,
        total_updates=total,
        first_common_step=start,
        last_common_step=common[-1]["step"],
        rank_latest_steps=[r[-1]["step"] for r in all_rows],
        history_begins_at_step1=start == 1,
        completed_epochs_in_this_history=epochs,
        loss_scope="All-rank, all-accumulation processed-sample mean; sampler repeats included",
        summed_update_max_seconds=sum(r["update_seconds_max"] for r in common),
        steady_mean_update_seconds=seconds,
        steady_processed_windows_per_second=batch / seconds if seconds else None,
        timing_scope=(
            "Per-update max rank duration; excludes cold loading, checkpoint/export I/O and barriers outside the"
            " trainer timer. Not phase wall time or allocated GPU-hours."
        ),
        actual_phase_wall_seconds=None,
        actual_allocated_gpu_hours=None,
        data=common,
    )


def plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["data"]
    steps, loss = [r["step"] for r in rows], [r["loss"] for r in rows]
    width = min(100, len(rows))
    smooth = [statistics.fmean(loss[max(0, i - width + 1) : i + 1]) for i in range(len(loss))]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    acceptance = report["purpose"] == "bounded_gpu_acceptance"
    fig.suptitle("Phoenix GPU acceptance only" if acceptance else "Phoenix training", weight="bold")
    left.plot(steps, loss, alpha=0.25, linewidth=0.7, color="#517cab")
    left.plot(steps, smooth, color="#1e4f77", label=f"All-{report['world_size']}-rank mean ({width}-step smoothing)")
    left.set_xscale("log")
    if all(x > 0 for x in loss):
        left.set_yscale("log")
    left.set(xlabel="Optimizer step (log)", ylabel="Training loss", title="Observed history")
    left.legend(fontsize=8)
    available = set.intersection(*(set(r["metrics"]) for r in rows))
    keys = [k for k in ("loss_action", "loss_video", "loss_vae", "loss_csvae") if k in available]
    if not keys:
        keys = sorted(available)
    for key in keys:
        right.plot(steps, [r["metrics"][key] for r in rows], label=key, linewidth=1)
    right.set(xlabel="Optimizer step", ylabel="Reported component value", title="All-rank components")
    if keys:
        right.legend(fontsize=7)
    for axis in (left, right):
        axis.grid(alpha=0.2)
    for ext in ("png", "svg"):
        fig.savefig(output.with_suffix("." + ext), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path)
    group.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.run:
        snapshot = capture_run(args.run)
        raw = gzip.compress(json.dumps(snapshot, separators=(",", ":")).encode(), mtime=0)
    else:
        raw = args.snapshot.read_bytes()
        snapshot = json.loads(gzip.decompress(raw))
    report = summarize(snapshot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    snap = args.output.with_suffix(".snapshot.json.gz")
    snap.write_bytes(raw)
    report.update(
        snapshot_sha256=digest(raw), snapshot=str(snap.resolve()), reporter_sha256=digest(Path(__file__).read_bytes())
    )
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    if args.plot:
        plot(report, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "data"}), flush=True)


if __name__ == "__main__":
    main()
