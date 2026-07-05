"""Engine-level repro: GraniteMoeHybrid fails to load in vLLM under
transformers >= 5.

    python repro_engine.py

Before the fix (vLLM main / nightly with transformers >= 5):

    KeyError: 'linear_attention'
      at granitemoehybrid.py: ALL_DECODER_LAYER_TYPES[config.layer_types[i]]

After the fix (ALL_DECODER_LAYER_TYPES accepts both naming conventions):
loads and generates normally.

Any CUDA GPU works; the failure is in model construction, before any
kernel runs. Uses the smallest GraniteMoeHybrid checkpoint.
"""

import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM, SamplingParams

llm = LLM(
    model="ibm-granite/granite-4.0-h-micro",
    enforce_eager=True,
    max_model_len=1024,
    gpu_memory_utilization=0.75,
    dtype="bfloat16",
)
out = llm.generate(
    ["The capital of France is"],
    SamplingParams(temperature=0.0, max_tokens=8),
)[0]
print("OK, model loaded and generated:", repr(out.outputs[0].text))
