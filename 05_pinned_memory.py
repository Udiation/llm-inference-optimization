"""
Step 5 — The memory-transfer bottleneck: pinned memory + async loading.

The story: a GPU pipeline is (1) copy the batch from CPU RAM to GPU, then
(2) compute. If the copy is slow and blocking, the GPU idles between
batches and nvidia-smi shows low utilization.

Two independent fixes, demonstrated separately and then combined:

  1. PINNED (page-locked) host memory — the GPU's DMA engine can read it
     directly, roughly doubling transfer bandwidth. (Pageable memory must
     first be staged into a pinned buffer by the driver.)

  2. OVERLAP — put the async copy (`non_blocking=True`) on a SEPARATE
     CUDA stream so it runs WHILE the default stream computes.
     Subtle but important: on a single stream, even a non_blocking copy
     still serializes with the kernels behind it. Overlap needs pinned
     memory AND a second stream. This is what DataLoader(pin_memory=True)
     plus prefetching gives you in real training/serving loops.

Timing note: CUDA events live on one stream, so for the multi-stream
pipeline we time with wall clock around torch.cuda.synchronize(), which
waits for ALL streams. Single-stream transfers are timed with CUDA events.
"""

import time
import torch

N_MB = 256                      # size of each "batch" we transfer
ITERS = 30


def event_ms(fn, iters=ITERS, warmup=3):
    """CUDA-event timing — correct for single-stream work."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / iters


def wall_ms(fn, iters=ITERS, warmup=3):
    """Wall-clock + full device sync — sees work on ALL streams."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main():
    assert torch.cuda.is_available(), "Run this on a GPU."
    n = N_MB * 1024 * 1024 // 4                 # float32 elements
    cpu_pageable = torch.randn(n)               # normal CPU tensor
    cpu_pinned = cpu_pageable.pin_memory()      # page-locked copy
    gpu_buf = torch.empty(n, device="cuda")

    # ---- 1. raw transfer speed: pageable vs pinned ----
    t_pageable = event_ms(lambda: gpu_buf.copy_(cpu_pageable))
    t_pinned = event_ms(lambda: gpu_buf.copy_(cpu_pinned, non_blocking=True))
    print(f"H2D copy of {N_MB} MB (CUDA events)")
    print(f"  pageable: {t_pageable:7.2f} ms   ({N_MB / t_pageable:6.1f} GB/s)")
    print(f"  pinned  : {t_pinned:7.2f} ms   ({N_MB / t_pinned:6.1f} GB/s)\n")

    # ---- 2. pipeline: transfer + compute per iteration ----
    # "compute" = a big matmul standing in for a model forward pass.
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")
    copy_stream = torch.cuda.Stream()           # side lane for transfers

    def pageable_sequential():                  # the slow baseline
        gpu_buf.copy_(cpu_pageable)             # slow copy, GPU compute waits
        torch.mm(a, b)

    def pinned_sequential():                    # faster copy, still in line
        gpu_buf.copy_(cpu_pinned, non_blocking=True)
        torch.mm(a, b)                          # same stream -> runs AFTER copy

    def pinned_overlapped():                    # copy and compute in parallel
        with torch.cuda.stream(copy_stream):
            gpu_buf.copy_(cpu_pinned, non_blocking=True)
        torch.mm(a, b)                          # default stream, runs NOW

    t1 = wall_ms(pageable_sequential)
    t2 = wall_ms(pinned_sequential)
    t3 = wall_ms(pinned_overlapped)

    print("pipeline iteration = one H2D copy + one 4096x4096 matmul "
          "(wall clock + full sync)")
    print(f"  pageable, same stream        : {t1:7.2f} ms")
    print(f"  pinned,   same stream        : {t2:7.2f} ms")
    print(f"  pinned + separate copy stream: {t3:7.2f} ms   "
          f"-> {t1 / t3:.2f}x vs baseline")

    print("\nTakeaway: pinned memory makes the copy ~2x faster; a second "
          "stream hides it behind compute entirely (cost ~ max(copy, "
          "compute) instead of copy + compute). Same GPU, no idle gaps — "
          "that is the GPU-utilization increase; watch nvidia-smi while "
          "this loops.")


if __name__ == "__main__":
    main()
