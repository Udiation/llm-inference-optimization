"""
Step 3 — INT8 post-training dynamic quantization.

What it does: stores the big weight matrices as INT8 (1 byte) instead of
FP32 (4 bytes) -> ~4x smaller model, and matmuls run in fast integer
arithmetic. "Dynamic" means activation scales are computed on the fly at
runtime, so NO calibration dataset is needed — the simplest useful
quantization.

Trade-off to mention in interviews: you lose a little numerical precision
(weights are rounded to 256 levels). For most language models the output
quality change is tiny, and step 4 measures the speed win.
"""

import os
from onnxruntime.quantization import quantize_dynamic, QuantType

FP32_PATH = "distilgpt2_fp32.onnx"
INT8_PATH = "distilgpt2_int8.onnx"


def size_mb(path):
    return os.path.getsize(path) / 1e6


def main():
    quantize_dynamic(
        FP32_PATH,
        INT8_PATH,
        weight_type=QuantType.QInt8,   # weights stored as signed 8-bit ints
    )
    print(f"FP32 model: {size_mb(FP32_PATH):8.1f} MB")
    print(f"INT8 model: {size_mb(INT8_PATH):8.1f} MB")
    print(f"compression: {size_mb(FP32_PATH) / size_mb(INT8_PATH):.2f}x smaller")


if __name__ == "__main__":
    main()
