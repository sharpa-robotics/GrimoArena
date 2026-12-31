# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""User-authorized, bounded real-GPU throughput probes; never formal training."""

import argparse
import fcntl
import json
import math
import os
import statistics
import subprocess
import threading
import time
import torch
from pathlib import Path

from phoenix_d01.io import atomic_json, file_sha256

PROBES = (
    "mot.mixtures.action.head.weight",
    "proprio_encoder.weight",
    "mot.mixtures.video.head.head.weight",
    "mot.mixtures.action.embodiment_prompt.embedding.d01_row",
)


def configure(model, backend):
    model.mot.attention_backend = backend
    model.mot.flex_masked_batches = backend == "flex"
    for name in ["flash", "mem_efficient", "cudnn"]:
        getattr(torch.backends.cuda, "enable_" + name + "_sdp")(backend == "flex")
    torch.backends.cuda.enable_math_sdp(True)


def construct(args, local):
    from phoenix_d01.checkpoint import load_initialization
    from phoenix_d01.d01_policy import build_d01_model

    torch.cuda.set_device(local)
    torch.set_num_threads(2)
    torch.manual_seed(42 + int(os.environ.get("RANK", "0")))
    locks = Path("/tmp/phoenix-performance-model-load")
    locks.mkdir(exist_ok=True)
    with (locks / f"slot_{local % 4}.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        print(json.dumps(dict(rank=int(os.environ.get("RANK", "0")), stage="loading_model")), flush=True)
        model = build_d01_model(args.prepared / "core.json", args.upstream_root, device=f"cuda:{local}")
        load_initialization(model, args.initialization)
        for module in (model.mot, model.proprio_encoder):
            module.to(dtype=torch.bfloat16)
        print(json.dumps(dict(rank=int(os.environ.get("RANK", "0")), stage="model_loaded_bf16")), flush=True)
    model.train()

    def forbidden(*a, **kw):
        raise RuntimeError("Cached benchmark invoked frozen visual/text encoder")

    model.joint_visual_encoder.encode = forbidden
    if model.text_encoder is not None:
        model.text_encoder.forward = forbidden
    return model


def data(args):
    from phoenix_d01.cache import CachedDataset
    from phoenix_d01.indexed_data import IndexedPhoenixDataset

    numeric = IndexedPhoenixDataset(args.prepared)
    cached = CachedDataset(args.cache, numeric)
    if len(cached) != 64 or cached.contract["scope"] != "pilot" or not cached.marker["gpu_features"]:
        raise ValueError("Performance probe requires the preserved real64-window pilot cache")
    # Timings retain CPU collation and H2D transfers. Working set is explicitly hot.
    samples = [cached[i] for i in range(64)]
    return numeric, samples


def batch(samples, start, micro):
    return torch.utils.data.default_collate([samples[(start + i) % len(samples)] for i in range(micro)])


def probe(args):
    from wam.training.losses import frame_training_loss

    model = construct(args, 0)
    numeric, samples = data(args)
    params = dict(model.named_parameters())
    probes = [params[n] for n in PROBES]
    results = []
    kernel_checks = []
    captured = []
    original_flex = model.mot._flex_attention

    def checked_flex(q, k, v, block, options, key_mask, empty):
        if not captured:
            captured.append((q.detach(), k.detach(), v.detach(), block, options, key_mask, empty))
        return original_flex(q, k, v, block, options, key_mask, empty)

    model.mot._flex_attention = checked_flex
    for backend, fused_cross in [("sdpa", False), ("flex", False), ("flex", True)]:
        configure(model, backend)
        if not fused_cross:
            for name in ["flash", "mem_efficient", "cudnn"]:
                getattr(torch.backends.cuda, "enable_" + name + "_sdp")(False)
        torch.manual_seed(42)
        began = time.monotonic()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, metrics = frame_training_loss(model, batch(samples, 0, 1))
        grads = torch.autograd.grad(loss, probes, allow_unused=False)
        if not torch.isfinite(loss) or any(not torch.isfinite(g).all() for g in grads):
            raise ValueError("Nonfinite kernel parity probe")
        results.append((float(loss), [g.detach().float().cpu() for g in grads]))
        print(
            json.dumps(
                dict(
                    stage="parity",
                    backend=backend,
                    fused_cross=fused_cross,
                    loss=float(loss),
                    seconds=time.monotonic() - began,
                )
            ),
            flush=True,
        )
        del grads, loss, metrics
    # Outside gradient-checkpoint contexts, independently check actual attention
    # outputs and Q/K/V derivatives against full FP32 math on the identical mask.
    from torch.nn import functional as F
    from torch.nn.attention.flex_attention import create_mask

    q, k, v, block, options, key_mask, empty = captured[0]
    with torch.random.fork_rng(devices=[q.device]), torch.autocast("cuda", enabled=False):
        torch.manual_seed(777)
        dense = create_mask(
            block.mask_mod, B=q.shape[0], H=q.shape[1], Q_LEN=q.shape[2], KV_LEN=k.shape[2], device=q.device
        )
        if key_mask is not None:
            valid = key_mask[:, None, None, :]
            if empty is not None:
                diag = (
                    torch.arange(q.shape[2], device=q.device)[:, None]
                    == torch.arange(k.shape[2], device=q.device)[None, :]
                )
                valid = valid | (empty[:, None, None, None] & diag[None, None])
            dense = dense & valid
        qb, kb, vb = (x.detach().requires_grad_(True) for x in (q, k, v))
        qf, kf, vf = (x.detach().float().requires_grad_(True) for x in (q, k, v))
        got = original_flex(qb, kb, vb, block, options, key_mask, empty)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=dense)
        go = torch.randn_like(got)
        gb = torch.autograd.grad(got, (qb, kb, vb), grad_outputs=go)
        gf = torch.autograd.grad(ref, (qf, kf, vf), grad_outputs=go.float())
        errors = [float((x.float() - y).norm() / y.norm().clamp_min(1e-12)) for x, y in zip(gb, gf)]
        forward = float((got.float() - ref).norm() / ref.norm().clamp_min(1e-12))
        check = dict(
            forward_relative_l2=forward,
            qkv_gradient_relative_l2=errors,
            reference="Actual captured joint attention QKV and dense mask; FP32 math SDPA",
        )
        kernel_checks.append(check)
        print(json.dumps(dict(stage="independent_kernel_reference", **check)), flush=True)
        if forward > 0.01 or max(errors) > 0.02:
            raise ValueError("Flex kernel differs materially from independent FP32 attention reference")
    captured.clear()
    del q, k, v, qb, kb, vb, qf, kf, vf, got, ref, gb, gf, go, dense
    comparisons = []
    for variant in [1, 2]:
        for name, a, b in zip(PROBES, results[0][1], results[variant][1]):
            rel = float((a - b).norm() / a.norm().clamp_min(1e-12))
            cosine = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
            row = dict(name=name, fused_cross=variant == 2, relative_l2=rel, cosine=cosine)
            comparisons.append(row)
            print(json.dumps(dict(stage="gradient_comparison", **row)), flush=True)
    loss_relative = max(abs(results[0][0] - r[0]) / abs(results[0][0]) for r in results[1:])
    if loss_relative > 0.005 or any(r["relative_l2"] > 0.10 or r["cosine"] < 0.995 for r in comparisons):
        raise ValueError("BF16 full-model kernel difference exceeds declared tolerance")
    if not kernel_checks:
        raise ValueError("Real Flex kernel was never exercised")
    model.mot._flex_attention = original_flex
    del results
    configure(model, "flex")
    capacity = []
    for micro in [1, 4, 8, 16]:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            began = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = frame_training_loss(model, batch(samples, 0, micro))
            loss.backward()
            torch.cuda.synchronize()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite capacity probe")
            row = dict(
                micro_batch=micro,
                passed=True,
                seconds=time.monotonic() - began,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                loss=float(loss),
            )
            del loss
        except torch.cuda.OutOfMemoryError:
            row = dict(
                micro_batch=micro,
                passed=False,
                error="CUDA OOM",
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            )
        capacity.append(row)
        print(json.dumps(dict(stage="capacity", **row)), flush=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        if not row["passed"]:
            break
    numeric.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.output,
        dict(
            schema="phoenix.d01.bf16_flex_probe.v1",
            passed=True,
            real_gpu=True,
            parameter_dtype="bfloat16",
            loss_relative_error=loss_relative,
            gradient_comparisons=comparisons,
            independent_attention_checks=kernel_checks,
            tolerance=dict(
                loss_relative=0.005,
                gradient_relative_l2=0.10,
                gradient_cosine_min=0.995,
                kernel_forward_relative_l2=0.01,
                kernel_qkv_gradient_relative_l2=0.02,
            ),
            capacity=capacity,
            optimizer_in_capacity_probe=False,
            formal_training_started=False,
        ),
    )


class Telemetry:
    def __init__(self, path):
        self.path = path
        self.phase = "build"
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        with self.path.open("x") as f:
            while not self.done.is_set():
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,power.draw",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=4,
                    )
                    rows = [[float(x.strip()) for x in s.split(",")] for s in out.splitlines() if s.strip()]
                    f.write(json.dumps(dict(at=time.time(), phase=self.phase, gpus=rows)) + "\n")
                    f.flush()
                except Exception as error:
                    f.write(json.dumps(dict(at=time.time(), phase=self.phase, error=str(error))) + "\n")
                    f.flush()
                self.done.wait(1)

    def start(self):
        self.thread.start()

    def close(self):
        self.done.set()
        self.thread.join(timeout=5)


def distributed(args):
    import itertools
    import torch.distributed as dist
    from datetime import timedelta

    import deepspeed
    from phoenix_d01.cache import CachedDataset
    from phoenix_d01.train import CachedTrainingModule

    rank, world, local = (int(os.environ[k]) for k in ["RANK", "WORLD_SIZE", "LOCAL_RANK"])
    if world != 32 or args.global_batch != 1024:
        raise ValueError("This bounded benchmark is only32ranks/global1024")
    if not args.probe_report or json.loads(args.probe_report.read_text()).get("passed") is not True:
        raise ValueError("Pass real BF16/Flex parity before distributed performance changes")
    args.output.mkdir(parents=True, exist_ok=True)
    telemetry = Telemetry(args.output / f"telemetry_node{rank // 8}.jsonl") if local == 0 else None
    if telemetry:
        telemetry.start()
    model = construct(args, local)
    configure(model, "flex")
    numeric, samples = data(args)
    cached_reader = CachedDataset(args.cache, numeric, deep=False)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    wrapped = CachedTrainingModule(model)
    initial_micro = args.micro_batches[0]
    gas = args.global_batch // (world * initial_micro)
    cfg = dict(
        train_micro_batch_size_per_gpu=initial_micro,
        gradient_accumulation_steps=gas,
        train_batch_size=1024,
        bf16={"enabled": True},
        fp16={"enabled": False},
        gradient_clipping=1,
        zero_optimization=dict(
            stage=1,
            overlap_comm=False,
            contiguous_gradients=False,
            reduce_bucket_size=200_000_000,
            allgather_bucket_size=200_000_000,
        ),
        zero_allow_untested_optimizer=True,
    )
    optimizer = torch.optim.AdamW(
        wrapped.parameters(), lr=2.5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, fused=True
    )
    engine, _, _, _ = deepspeed.initialize(model=wrapped, optimizer=optimizer, config=cfg, dist_init_required=False)
    if any(p.dtype != torch.bfloat16 for p in engine.module.parameters()):
        raise ValueError("Model parameters not BF16")
    if any(p.dtype != torch.float32 for p in engine.optimizer.single_partition_of_fp32_groups):
        raise ValueError("Optimizer master state not FP32")
    summaries = []
    cursor = 0
    log = (args.output / f"metrics_rank_{rank}.jsonl").open("x")
    try:
        for data_mode, micro in itertools.product(args.data_modes, args.micro_batches):
            gas = 1024 // (32 * micro)
            if 32 * micro * gas != 1024:
                raise ValueError("Nonintegral global batch")
            engine.set_train_micro_batch_size(micro)
            engine.set_train_batch_size(1024)
            engine.optimizer.gradient_accumulation_steps = gas
            if engine.micro_steps % gas:
                raise ValueError("Microbatch switch outside clean accumulation boundary")
            torch.cuda.reset_peak_memory_stats(local)
            phase_start = None
            updates = []
            for index in range(args.warmup + args.updates):
                measured = index >= args.warmup
                phase = ("timed" if measured else "warmup") + f"_{data_mode}_b{micro}"
                if telemetry:
                    telemetry.phase = phase
                if index in [0, args.warmup]:
                    dist.barrier()
                    torch.cuda.synchronize()
                    if measured:
                        phase_start = time.time()
                began = time.perf_counter()
                expected = engine.global_steps + 1
                for j in range(gas):
                    sample = batch(samples if data_mode == "resident" else cached_reader, cursor + rank * micro, micro)
                    cursor += world * micro
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, _ = engine(sample)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite performance loss")
                    engine.backward(loss)
                    engine.step()
                torch.cuda.synchronize()
                if engine.global_steps != expected or engine.skipped_steps:
                    raise ValueError("Optimizer update skipped")
                norm = float(engine.get_global_grad_norm())
                if not math.isfinite(norm) or norm <= 0:
                    raise ValueError("Nonfinite or missing gradients")
                seconds = time.perf_counter() - began
                slowest = torch.tensor(seconds, device=f"cuda:{local}", dtype=torch.float64)
                dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                row = dict(
                    at=time.time(),
                    rank=rank,
                    data_source=data_mode,
                    micro_batch=micro,
                    accumulation=gas,
                    global_batch=1024,
                    index=index,
                    measured=measured,
                    seconds=seconds,
                    slowest_rank_seconds=float(slowest),
                    loss=float(loss.detach()),
                    global_grad_norm=norm,
                    optimizer_step=engine.global_steps,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(local),
                )
                log.write(json.dumps(row) + "\n")
                log.flush()
                if measured:
                    updates.append(float(slowest))
                if rank == 0:
                    print(json.dumps(row), flush=True)
            dist.barrier()
            torch.cuda.synchronize()
            ended = time.time()
            summary = dict(
                data_source=data_mode,
                micro_batch=micro,
                accumulation=gas,
                global_batch=1024,
                warmup_updates=args.warmup,
                timed_updates=args.updates,
                median_slowest_rank_seconds=statistics.median(updates),
                mean_slowest_rank_seconds=statistics.mean(updates),
                timed_wall_seconds=ended - phase_start,
                global_windows_per_second=args.updates * 1024 / (ended - phase_start),
                timed_start=phase_start,
                timed_end=ended,
            )
            summaries.append(summary)
            if rank == 0:
                atomic_json(args.output / "summary.partial.json", dict(configurations=summaries))
        finite = True
        for param in engine.optimizer.single_partition_of_fp32_groups:
            if not torch.isfinite(param).all():
                finite = False
        for state in engine.optimizer.optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and not torch.isfinite(value).all():
                    finite = False
        bad = torch.tensor(int(not finite), device=f"cuda:{local}")
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bool(bad):
            raise ValueError("Nonfinite FP32 optimizer master/moment state")
        if rank == 0:
            atomic_json(
                args.output / "summary.json",
                dict(
                    schema="phoenix.d01.global1024.performance.v1",
                    passed=True,
                    real_gpu=True,
                    world_size=32,
                    all32ranks_fp32_optimizer_states_finite=True,
                    parameter_dtype="bfloat16",
                    master_dtype="float32",
                    zero_stage=1,
                    attention_backend="flex",
                    gradient_checkpointing=True,
                    gradient_accumulation_dtype=str(engine.optimizer.gradient_accumulation_dtype),
                    flex_kernel_compiled=model.mot._flex_attention_compiled,
                    configurations=summaries,
                    real_distinct_cached_windows=64,
                    cache_scope=(
                        "Repeated64-window working set; resident isolates compute/communication; cached includes the"
                        " existing numeric H5/cache reader; neither is full1.1TiB cache throughput"
                    ),
                    formal_training_started=False,
                    probe_sha256=file_sha256(args.probe_report),
                ),
            )
    finally:
        log.close()
        numeric.close()
        if telemetry:
            telemetry.close()
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["probe", "distributed"])
    for name in ["prepared", "cache", "initialization", "upstream-root", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--probe-report", type=Path)
    p.add_argument("--micro-batches", type=int, nargs="+", default=[8])
    p.add_argument("--data-modes", nargs="+", choices=["resident", "cached"], default=["resident", "cached"])
    p.add_argument("--global-batch", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--updates", type=int, default=12)
    a = p.parse_args()
    if not 1 <= a.warmup <= 8 or not 8 <= a.updates <= 32 or any(b not in [1, 2, 4, 8, 16] for b in a.micro_batches):
        raise ValueError("Out of bounded performance scope")
    from phoenix_d01.gpu import require_gpu

    require_gpu()
    if a.mode == "probe":
        probe(a)
    else:
        cache = os.environ.get("TRITON_CACHE_DIR")
        try:
            distributed(a)
        finally:
            # DeepSpeed's inference-only atexit cache writer uses a fixed .tmp
            # name. Give each process a private destination after timing ends.
            if cache:
                os.environ["TRITON_CACHE_DIR"] = str(Path(cache) / "exit_autotune" / os.environ.get("RANK", "0"))


if __name__ == "__main__":
    main()
