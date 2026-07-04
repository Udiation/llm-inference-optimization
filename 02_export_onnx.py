"""
Step 2 — Export the model to ONNX.

ONNX is a framework-neutral graph format. Once exported, the model can run
in ONNX Runtime, which applies graph optimizations (operator fusion,
constant folding) and runs without Python/PyTorch overhead — and it is the
doorway to INT8 quantization in step 3.

We wrap the HF model so the graph has ONE clean input (input_ids) and ONE
clean output (logits), and we disable the KV cache so the traced graph is
a simple pure function.
"""

import torch
from transformers import AutoModelForCausalLM

MODEL_ID = "distilgpt2"
OUT_PATH = "distilgpt2_fp32.onnx"


class LogitsOnly(torch.nn.Module):
    """HF models return a dict of many tensors; ONNX export is cleanest
    with a single tensor out, so we keep only the logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids).logits


def main():
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.config.use_cache = False          # no KV-cache tensors in the graph
    model.eval()
    wrapped = LogitsOnly(model)

    dummy = torch.randint(0, model.config.vocab_size, (1, 16))  # example input

    torch.onnx.export(
        wrapped,
        (dummy,),
        OUT_PATH,
        input_names=["input_ids"],
        output_names=["logits"],
        # let batch and sequence length vary at runtime:
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        },
        opset_version=17,
    )
    print(f"exported -> {OUT_PATH}")

    # sanity check: ONNX Runtime output must match PyTorch
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(OUT_PATH, providers=["CPUExecutionProvider"])
    test = torch.randint(0, model.config.vocab_size, (2, 12))
    with torch.inference_mode():
        ref = wrapped(test).numpy()
    out = sess.run(None, {"input_ids": test.numpy()})[0]
    print(f"max abs diff PyTorch vs ONNX: {np.abs(ref - out).max():.2e} "
          "(should be ~1e-5 or smaller)")


if __name__ == "__main__":
    main()
