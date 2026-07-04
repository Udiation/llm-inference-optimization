# LLM Inference Optimization for Constrained Deployment

Take a small LLM (distilgpt2) and make it fast and small enough for constrained hardware, measuring every step honestly.

The pipeline, in order:

| Step | File | What it shows |
|------|------|---------------|
| 1 | `01_baseline_gpu.py` | FP32 PyTorch baseline on GPU, timed with **CUDA events**, latency vs throughput across batch sizes |
| 2 | `02_export_onnx.py` | Export to **ONNX** with dynamic axes + numerical parity check vs PyTorch |
| 3 | `03_quantize_int8.py` | **INT8 post-training dynamic quantization** → ~4× smaller weights |
| 4 | `04_benchmark_onnx.py` | FP32 vs INT8 latency/throughput + next-token agreement (accuracy–efficiency trade-off) |
| 5 | `05_pinned_memory.py` | The transfer bottleneck: **pinned memory + async copies on a separate CUDA stream**, and how they raise GPU utilization |

## Run it (free Colab T4)

```bash
pip install -r requirements.txt
python 01_baseline_gpu.py      # needs GPU
python 02_export_onnx.py       # CPU is fine
python 03_quantize_int8.py
python 04_benchmark_onnx.py
python 05_pinned_memory.py     # needs GPU
```

## The story in plain words

1. **Measure first.** The baseline gives real numbers with CUDA events (GPU work is async, so `time.time()` lies).
2. **ONNX** turns the model into a portable graph that ONNX Runtime can fuse and run without Python overhead.
3. **INT8** stores weights in 1 byte instead of 4. Dynamic quantization needs no calibration data — the simplest quantization that actually ships.
4. **Verify, then celebrate.** Speed means nothing if outputs change, so step 4 checks the INT8 model picks the same next tokens before reporting the speedup.
5. **Feed the GPU properly.** A blocked, pageable copy leaves the GPU idle between batches. Pinned memory makes the copy ~2× faster, and putting the async copy on a separate CUDA stream hides it behind compute entirely (same-stream ops serialize even with `non_blocking=True`) — that's the fix behind "GPU utilization went up".

## Results (fill in from your own run)

| Metric | FP32 | INT8 |
|--------|------|------|
| Model size | ~330 MB | ~__ MB |
| Latency, batch 1 (CPU) | __ ms | __ ms |
| Next-token agreement | — | __% |

| Pipeline (256 MB transfer + matmul) | ms/iter |
|-------------------------------------|---------|
| pageable, same stream | __ |
| pinned, same stream | __ |
| pinned + separate copy stream | __ |

Run the scripts and replace the blanks with your measured numbers before quoting them.

## Notes

- Dynamic INT8 here targets **CPU** inference (the classic constrained-deployment case). The GPU equivalent is FP16/INT8 via **TensorRT** — same principle, different runtime.
- KV cache is disabled for a clean single-forward graph; caching/decoding optimizations are a separate (bigger) topic.
