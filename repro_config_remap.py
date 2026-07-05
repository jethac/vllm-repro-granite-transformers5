"""Show the transformers >= 5 ``layer_types`` rewrite that breaks vLLM's
GraniteMoeHybrid support. CPU-only, no GPU or vLLM needed — just transformers.

Expected output under transformers >= 5.0:

    config.json on the Hub : {'mamba': 36, 'attention': 4}
    after AutoConfig load  : {'linear_attention': 36, 'full_attention': 4}

i.e. the checkpoint stores the legacy names, and transformers rewrites them in
memory on every load (``remap_legacy_layer_types`` in configuration_utils.py,
called from ``GraniteMoeHybridConfig.__post_init__``). vLLM's
``ALL_DECODER_LAYER_TYPES`` in granitemoehybrid.py keys only the legacy names,
so engine init fails with ``KeyError: 'linear_attention'``.

Under transformers 4.x the two lines match and vLLM works.
"""

import json
import urllib.request
from collections import Counter

import transformers
from transformers import AutoConfig

MODEL = "ibm-granite/granite-4.0-h-micro"

raw = json.load(
    urllib.request.urlopen(f"https://huggingface.co/{MODEL}/raw/main/config.json")
)
print("transformers version  :", transformers.__version__)
print("config.json on the Hub:", dict(Counter(raw["layer_types"])))

cfg = AutoConfig.from_pretrained(MODEL)
print("after AutoConfig load :", dict(Counter(cfg.layer_types)))

if set(cfg.layer_types) - set(raw["layer_types"]):
    print(
        "\n=> transformers rewrote the layer_types values on load. "
        "vLLM's ALL_DECODER_LAYER_TYPES (granitemoehybrid.py) only knows the "
        "on-Hub names -> KeyError: 'linear_attention' at engine init."
    )
else:
    print("\n=> no rewrite (transformers < 5): vLLM loads this model fine.")
