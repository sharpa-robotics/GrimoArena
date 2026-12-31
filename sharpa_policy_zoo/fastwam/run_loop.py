# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Deadline-aware native-objective training and bounded, completed checkpoint retention."""

import json
import math
import shutil
import time
from pathlib import Path


def directory_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file() and not p.is_symlink())


def finalize_checkpoint(root, step, world, budget_gib=None, *, keep=2, pinned_steps=()):
    if type(keep) is not int or keep < 1:
        raise ValueError("Checkpoint retention must be positive")
    if budget_gib is not None and (not math.isfinite(budget_gib) or budget_gib <= 0):
        raise ValueError("Storage budget must be positive and finite")
    root = Path(root)
    state = root / "checkpoints/state" / f"step_{step:06d}"
    weights = root / "checkpoints/weights" / f"step_{step:06d}.pt"
    files = [p for p in state.rglob("*") if p.is_file()]
    if not weights.is_file() or weights.stat().st_size < 1000000000:
        raise ValueError("Incomplete weights checkpoint")
    if not (state / "trainer_state.json").is_file() or len(files) < world:
        raise ValueError("Incomplete distributed checkpoint")
    report = dict(
        step=step,
        world_size=world,
        state_bytes=directory_bytes(state),
        weights_bytes=weights.stat().st_size,
        files=len(files),
        completed_at=time.time(),
    )
    (state / "COMPLETE.json").write_text(json.dumps(report, indent=2) + "\n")
    completed = sorted(p for p in state.parent.glob("step_*") if (p / "COMPLETE.json").is_file())
    rolling = [path for path in completed if int(path.name.removeprefix("step_")) not in pinned_steps]
    for old in rolling[:-keep]:
        shutil.rmtree(old)
        old_weights = weights.parent / (old.name + ".pt")
        old_weights.unlink(missing_ok=True)
    report["retained_run_bytes"] = directory_bytes(root.parent)
    if budget_gib is not None and report["retained_run_bytes"] > budget_gib * 1024**3:
        raise RuntimeError("Configured storage budget exceeded; checkpoint preserved")
    return report


def train_loop(trainer, *, stop_after_step=None, event):
    import torch
    import torch.distributed as dist

    trainer._set_dit_only_train_mode()
    trainer.run_start_step = trainer.global_step
    trainer.run_start_time = time.perf_counter()
    data_iter = iter(trainer.train_loader)
    execution = trainer.cfg.get("execution") or {}
    stop_time = execution.get("training_stop_unix")
    deadline = float(stop_time) if stop_time is not None else float("inf")
    accum_loss = 0.0
    accum_metrics = {}
    micro_count = 0
    last = time.perf_counter()
    while trainer.global_step < trainer.max_steps:
        try:
            sample = next(data_iter)
            trainer.batch_in_epoch += 1
        except StopIteration:
            trainer.save_checkpoint()
            publish_epoch_checkpoint(trainer, trainer.epoch + 1, event)
            trainer.epoch += 1
            trainer.batch_in_epoch = 0
            trainer.train_sampler.clear_resume_batch_offset()
            data_iter = iter(trainer.train_loader)
            continue
        with trainer.accelerator.accumulate(trainer.model):
            model = (
                trainer.model
                if hasattr(trainer.model, "training_loss")
                else trainer.accelerator.unwrap_model(trainer.model)
            )
            with trainer.accelerator.autocast():
                loss, metrics = model.training_loss(sample)
            # Accelerate's DeepSpeed backward performs engine.step on each microbatch.
            # Explicit boundary keeps engine and Accelerator accumulation in agreement.
            if hasattr(trainer.model, "set_gradient_accumulation_boundary"):
                trainer.model.set_gradient_accumulation_boundary(trainer.accelerator.sync_gradients)
            trainer.accelerator.backward(loss)
            accum_loss += float(loss.detach())
            for key, value in metrics.items():
                accum_metrics[key] = accum_metrics.get(key, 0.0) + float(value)
            micro_count += 1
            if not trainer.accelerator.sync_gradients:
                continue
            trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), trainer.max_grad_norm)
            trainer.optimizer.step()
            if not trainer.accelerator.optimizer_step_was_skipped:
                trainer.scheduler.step()
            trainer.optimizer.zero_grad(set_to_none=True)
            trainer.global_step += 1
            step = trainer.global_step
            vals = [accum_loss / micro_count] + [accum_metrics[k] / micro_count for k in sorted(accum_metrics)]
            result = torch.tensor(vals, device=trainer.accelerator.device)
            dist.all_reduce(result)
            result /= trainer.accelerator.num_processes
            elapsed = time.perf_counter() - last
            if trainer.accelerator.is_main_process:
                record = dict(
                    step=step,
                    epoch=trainer.epoch,
                    loss=float(result[0]),
                    metrics=dict(zip(sorted(accum_metrics), result[1:].tolist())),
                    learning_rate=float(trainer.optimizer.param_groups[0]["lr"]),
                    microbatches=micro_count,
                    effective_batch=micro_count * trainer.batch_size * trainer.accelerator.num_processes,
                    seconds=elapsed,
                    gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                )
                with (Path(trainer.output_dir) / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(dict(time=time.time(), **record)) + "\n")
                if step <= 5 or step % trainer.log_every == 0:
                    print("TRAIN " + json.dumps(record), flush=True)
            accum_loss, accum_metrics, micro_count = 0.0, {}, 0
            # Rank0 broadcasts its clock/stop-file decision to all ranks at an update boundary.
            stop = (
                torch.tensor(
                    int(time.time() >= deadline or (Path(trainer.output_dir) / "STOP").exists()),
                    device=trainer.accelerator.device,
                )
                if trainer.accelerator.is_main_process
                else torch.zeros((), dtype=torch.int64, device=trainer.accelerator.device)
            )
            dist.broadcast(stop, 0)
            end = (
                bool(stop.item())
                or step >= trainer.max_steps
                or (stop_after_step is not None and step >= stop_after_step)
            )
            if step == 100:
                trainer.accelerator.wait_for_everyone()
                if trainer.accelerator.is_main_process:
                    path = trainer._save_weights_checkpoint("step_000100")
                    event("early_inference_weights", step=step, path=path)
                trainer.accelerator.wait_for_everyone()
            if end or (trainer.save_every > 0 and step % trainer.save_every == 0):
                trainer.save_checkpoint()
            if step >= trainer.max_steps and trainer.cfg.get("max_steps") is None:
                publish_epoch_checkpoint(trainer, trainer.epoch + 1, event)
            if end:
                event(
                    "training_loop_stopped",
                    step=step,
                    deadline=bool(stop.item()),
                    max_steps=trainer.max_steps,
                )
                return
            last = time.perf_counter()


def publish_epoch_checkpoint(trainer, completed_epochs, event):
    """Publish an epoch identity only after every rank commits its checkpoint."""
    if trainer.accelerator.is_main_process:
        root = Path(trainer.output_dir)
        state = root / "checkpoints/state" / f"step_{trainer.global_step:06d}"
        marker = json.loads((state / "COMPLETE.json").read_text())
        assert marker["step"] == trainer.global_step
        assert marker["world_size"] == trainer.accelerator.num_processes
        report = dict(
            epoch=completed_epochs,
            step=trainer.global_step,
            world_size=trainer.accelerator.num_processes,
            state=str(state),
            weights=str(root / "checkpoints/weights" / f"step_{trainer.global_step:06d}.pt"),
            weights_bytes=marker["weights_bytes"],
            completed_at=marker["completed_at"],
        )
        folder = root / "checkpoints/epochs"
        folder.mkdir(exist_ok=True)
        path = folder / f"epoch_{completed_epochs:02d}.json"
        temporary = path.with_suffix(".pending")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(path)
        event("epoch_checkpoint_committed", **report)
    trainer.accelerator.wait_for_everyone()
