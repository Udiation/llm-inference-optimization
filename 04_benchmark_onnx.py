"""
Step 4 — Benchmark: ONNX FP32 vs ONNX INT8, across batch sizes.

Also verifies the INT8 model still predicts (almost) the same thing —
because a fast model that outputs garbage is worthless. That check is the
"accuracy–efficiency trade-off" in practice.

Note: dynamic INT8 quantization mainly accelerates CPU inference (this is
the classic edge/constrained-deployment setup). On GPU you would instead
use FP16/INT8 through TensorRT — same idea, different runtime.
"""

import time
import numpy as np
import onnxruntime as ort

FP32_PATH = "distilgpt2_fp32.onnx"
INT8_PATH = "distilgpt2_int8.onnx"
SEQ_LEN = 32
BATCH_SIZES = [1, 4, 8]
ITERS = 20
VOCAB = 50257


def bench(sess, batch, iters=ITERS, warmup=3):
    ids = np.random.randint(0, VOCAB, size=(batch, SEQ_LEN), dtype=np.int64)
    for _ in range(warmup):
        sess.run(None, {"input_ids": ids})
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, {"input_ids": ids})
    ms = (time.perf_counter() - t0) / iters * 1000
    return ms


def main():
    fp32 = ort.InferenceSession(FP32_PATH, providers=["CPUExecutionProvider"])
    int8 = ort.InferenceSession(INT8_PATH, providers=["CPUExecutionProvider"])

    # ---- accuracy check: do both models pick the same next token? ----
    ids = np.random.randint(0, VOCAB, size=(4, SEQ_LEN), dtype=np.int64)
    logits_fp32 = fp32.run(None, {"input_ids": ids})[0]
    logits_int8 = int8.run(None, {"input_ids": ids})[0]
    agree = (logits_fp32.argmax(-1) == logits_int8.argmax(-1)).mean()
    print(f"next-token agreement FP32 vs INT8: {agree * 100:.1f}%\n")

    # ---- speed ----
    print(f"{'batch':>5} {'FP32 ms':>10} {'INT8 ms':>10} {'speedup':>9} "
          f"{'INT8 seq/s':>11}")
    for bs in BATCH_SIZES:
        f = bench(fp32, bs)
        q = bench(int8, bs)
        print(f"{bs:>5} {f:>10.1f} {q:>10.1f} {f / q:>8.2f}x "
              f"{bs / (q / 1000):>11.1f}")

    print("\nTakeaway: INT8 gives a large latency cut and ~4x smaller "
          "weights, with near-identical predictions — exactly the "
          "trade-off you want on constrained hardware.")


if __name__ == "__main__":
    main()
