import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(base, patch=None):
    base = Path(base)
    if patch is not None:
        patch = Path(patch)
        manifest = json.loads((patch / "manifest.json").read_text(encoding="utf-8"))
        for file, expected in ((base / "model.safetensors", manifest["base_sha256"]),
                               (patch / "factors.safetensors", manifest["factors_sha256"])):
            with file.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Digest mismatch: {file.name}")
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    if patch is not None:
        factors = load_file(patch / "factors.safetensors")
        ranks = manifest["ranks"]
        expected_keys = {f"layer_{i}.{side}" for i in ranks for side in ("left", "right")}
        if set(factors) != expected_keys:
            raise ValueError("Unexpected factor inventory")
        for index, rank in ranks.items():
            attention = model.model.layers[int(index)].self_attn
            projection = attention.o_proj
            left, right = (factors[f"layer_{index}.{side}"] for side in ("left", "right"))
            if (left.shape != (projection.out_features, rank)
                or right.shape != (rank, projection.in_features) or projection.bias is not None
                or left.dtype != torch.bfloat16 or right.dtype != torch.bfloat16):
                raise ValueError(f"Invalid factors at layer {index}")
            down = torch.nn.Linear(projection.in_features, rank, bias=False)
            up = torch.nn.Linear(rank, projection.out_features, bias=False)
            down.weight = torch.nn.Parameter(right.float(), requires_grad=False)
            up.weight = torch.nn.Parameter(left.float(), requires_grad=False)
            attention.o_proj = torch.nn.Sequential(down, up)
    return model, AutoTokenizer.from_pretrained(base, local_files_only=True)
