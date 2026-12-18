# MoEL folded weight space

Twelve attention output projections in SmolLM2-135M are replaced with rank-196 factors. Both models use the same tokenizer and produce text completions.

```text
attention state (576) → right factor (196) → left factor (576) → remaining model → next token
```

![Portrait still from MoEL folded weight space](cover.jpg)

## CPU quickstart

Use Python 3.13, PyTorch 2.15.0 CPU, Transformers 4.57.6, and Safetensors. Supply a local base checkpoint matching the digest in [the manifest](checkpoint/manifest.json).

```sh
python compare.py /path/to/SmolLM2-135M --output generation.json
```

The trace records greedy tokens from both models and indicates whether each prediction used the same prefix.

[Recorded generation](generation.json) · [Checkpoint card](checkpoint/README.md)

[Portrait film](https://huggingface.co/polartown/folded-smollm2/resolve/main/media/moel-folded-weight-space.mp4) · [Download the factors](https://huggingface.co/polartown/folded-smollm2)

## Hugging Face

Download the public factors and the matching base, then run the same comparison.

```python
from huggingface_hub import snapshot_download
from compare import run

base = snapshot_download("HuggingFaceTB/SmolLM2-135M")
patch = snapshot_download("polartown/folded-smollm2", allow_patterns=["manifest.json", "factors.safetensors"])
trace = run(base, patch, "The capital of France is", 16)
print(trace["rows"][-1]["folded"])
```

The loader checks both weight files against the manifest before inference.

The film shows one layer's projection geometry, followed by a separate prompt replay. For the included prompt, the two models chose the same 16 tokens and repeated the prompt's phrasing.

| Allocation | BF16 slice bytes saved | Teacher KL | Mean NLL delta | Top token agreement |
| --- | ---: | ---: | ---: | ---: |
| Eight rank-150 projections | 2,543,616 | 0.03084 | +0.02190 | 89.14% |
| Twelve rank-196 projections | 2,543,616 | 0.02300 | +0.01855 | 90.53% |

The comparison uses nine 224-token document prefixes. NLL deltas are relative to the dense model. The saving is 31.9% of the twelve-projection slice. See [technical report](paper.md).
