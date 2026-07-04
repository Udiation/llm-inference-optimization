"""
Step 1 — Baseline: FP32 PyTorch inference on GPU, timed with CUDA events.

Model: distilgpt2 (a small GPT-2, ~82M params) so everything runs on a free
Colab T4. We measure one forward pass (the unit of work in serving), across
several batch sizes, because latency and throughput trade off differently
as batch grows.

Why CUDA events and not time.time()? GPU work is asynchronous — the Python
line returns before the GPU finishes. CUDA events are timestamps recorded
on the GPU itself, so they measure real kernel time.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "distilgpt2"
PROMPT = "Machine learning systems must be optimized for latency and memory"
BATCH_SIZES = [1, 4, 8, 16]
ITERS = 50


def cuda_time(fn, iters=ITERS, warmup=5):
    """Average milliseconds per call, measured with CUDA events."""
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


def main():
    assert torch.cuda.is_available(), "Run this on a GPU (e.g. Colab T4)."
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).cuda().eval()

    base_ids = tok(PROMPT, return_tensors="pt").input_ids.cuda()
    seq_len = base_ids.shape[1]
    print(f"model={MODEL_ID}  seq_len={seq_len}  dtype=float32\n")
    print(f"{'batch':>5} {'latency (ms)':>14} {'throughput (seq/s)':>20}")

    with torch.inference_mode():
        for bs in BATCH_SIZES:
            ids = base_ids.repeat(bs, 1)           # same prompt, batched
            ms = cuda_time(lambda: model(ids))
            print(f"{bs:>5} {ms:>14.2f} {bs / (ms / 1000):>20.1f}")

    print("\nTakeaway: bigger batches amortize fixed costs -> throughput "
          "rises, but per-request latency rises too. Serving is about "
          "picking the right point on that curve.")


if __name__ == "__main__":
    main()
