# vLLM repro: GraniteMoeHybrid cannot load under transformers >= 5

Minimal reproduction for a vLLM regression: **every GraniteMoeHybrid checkpoint
(Granite 4.0 hybrid family) fails at engine init with `KeyError:
'linear_attention'`** once vLLM's `transformers` dependency crossed 5.0.

## Root cause

transformers >= 5 standardizes hybrid layer-type names and rewrites the legacy
values **on every config load**:

```python
# transformers src/transformers/configuration_utils.py (v5.13.0)
_LEGACY_LAYER_TYPE_REMAP = {
    "mamba": "linear_attention",
    "attention": "full_attention",
}
```

applied by `GraniteMoeHybridConfig.__post_init__` via
`remap_legacy_layer_types`. The Hub checkpoints are unchanged — e.g.
`ibm-granite/granite-4.0-h-micro` stores
`layer_types = ["mamba" x36, "attention" x4]` — the rename happens in memory.

vLLM constructs decoder layers with:

```python
# vllm/model_executor/models/granitemoehybrid.py
ALL_DECODER_LAYER_TYPES = {
    "attention": GraniteMoeHybridAttentionDecoderLayer,
    "mamba": GraniteMoeHybridMambaDecoderLayer,
}
...
layer_class = ALL_DECODER_LAYER_TYPES[config.layer_types[layer_idx]]  # KeyError
```

`ModelConfig.get_num_layers_by_block_type` (vllm/config/model.py) has the same
latent issue: it compares legacy names against `layers_block_type`, which under
transformers >= 5 is an attribute alias of the *remapped* `layer_types`.

## Reproduce

**No GPU needed — watch the rename happen (seconds):**

```bash
pip install "transformers>=5" && python repro_config_remap.py
```

```
config.json on the Hub : {'mamba': 36, 'attention': 4}
after AutoConfig load  : {'linear_attention': 36, 'full_attention': 4}
```

**Engine-level (any CUDA GPU; fails during model construction):**

```bash
pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly
python repro_engine.py
```

Expected failure (captured from vLLM 0.24.0 nightly):

```
File ".../vllm/model_executor/models/granitemoehybrid.py", line 347, in get_layer
  layer_class = ALL_DECODER_LAYER_TYPES[config.layer_types[layer_idx]]
                ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
KeyError: 'linear_attention'
```

**Verify the fix (the actual patch, not a workaround):**

```bash
pip install "git+https://github.com/jethac/vllm.git@fix/granitemoehybrid-transformers5-layer-types" \
  --no-deps --force-reinstall --no-build-isolation  # or apply the 2-file diff to site-packages
python repro_engine.py   # -> OK, model loaded and generated: ...
```

(The diff is small enough to apply by hand: add the two `full_attention` /
`linear_attention` keys to `ALL_DECODER_LAYER_TYPES` in
`vllm/model_executor/models/granitemoehybrid.py`.)

## Fix

Accept both naming conventions in `ALL_DECODER_LAYER_TYPES`, and normalize
both sides of the comparison in `get_num_layers_by_block_type`. Verified on an
RTX PRO 6000 (vLLM 0.24.0 nightly, transformers 5.13.0): unpatched fails with
the KeyError; patched, `granite-4.0-h-micro` loads and generates (83.5 tok/s
baseline in the config used here).

Blast-radius notes, checked per-config at transformers v5.13.0: `zamba2` also
gets remapped but vLLM's zamba2 path keys on `"hybrid"` (not remapped) and is
unaffected; `nemotron_h` remaps in HF but vLLM vendors its own
`NemotronHConfig`; `bamba`/`jamba`/`falcon_h1` are not remapped at 5.13.0 but
would be exposed by the same vLLM code paths if HF standardizes them later.

## Tested environment

- vLLM 0.24.0 nightly (`--extra-index-url https://wheels.vllm.ai/nightly`)
- transformers 5.13.0, torch 2.11.0+cu130, triton 3.6.0
- NVIDIA RTX PRO 6000 Blackwell WS (the failure is GPU-agnostic: it occurs in
  model construction before any kernel runs; `repro_config_remap.py` needs no
  GPU at all)
