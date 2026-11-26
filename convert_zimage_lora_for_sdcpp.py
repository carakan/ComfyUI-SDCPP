#!/usr/bin/env python3
"""PLATFORM: macos-mps — convert a ComfyUI-format Z-Image LoRA for stable-diffusion.cpp.

stable-diffusion.cpp looks up LoRA tensors by name:

    lora.<model tensor name>.lora_down
    lora.<model tensor name>.lora_up

ComfyUI writes them the other way round:

    diffusion_model.<module>.lora_A.weight
    diffusion_model.<module>.lora_B.weight

and Z-Image is the one model where a plain rename is not enough. sd.cpp
builds Z-Image with *fused* attention, so the model tensors are

    layers.N.attention.qkv.weight    (rows stacked q, then k, then v)
    layers.N.attention.out.weight

while ComfyUI trains Z-Image with *split* attention:

    layers.N.attention.to_q / to_k / to_v
    layers.N.attention.to_out.0

A renamed LoRA therefore binds the 120 non-attention modules and silently
does nothing to the attention, which is where most of the effect lives. This
script merges the three split adapters into the fused one:

    lora.layers.N.attention.qkv.weight.lora_down   [3*rank, in]
    lora.layers.N.attention.qkv.weight.lora_up     [out, 3*rank]

The merge is exact. With down_fused = blockdiag(down_q, down_k, down_v) and
up_fused = vstack(up_q, up_k, up_v), the product up_fused @ down_fused is
the stacked q, k and v deltas, which is what the fused weight needs since
its rows are stacked q, k, v in that order.

Both ComfyUI and sd.cpp scale a LoRA that carries no alpha tensor by 1.0, so
no alpha is written and the strength in the prompt means the same thing in
both. Tensor data is copied verbatim, only the keys change.

Usage:

    python convert_zimage_lora_for_sdcpp.py <in.safetensors> [out.safetensors] [dtype]

Without an output path the result is written next to the input as
<name>.sdcpp.safetensors. The dtype argument (default f16) casts the LoRA
weights; f16 is small and every backend has a fast f16 path.
"""
import os
import re
import sys

import torch
from safetensors.torch import load_file, save_file

ATTENTION = re.compile(r"^(layers\.\d+)\.attention\.(to_q|to_k|to_v)$")
OUTPUT = re.compile(r"^(layers\.\d+)\.attention\.to_out\.0$")


def module_of(name):
    """ComfyUI key -> module path, or None for keys that are not LoRA weights."""
    for suffix in (".lora_A.weight", ".lora_B.weight"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return None


def strip_prefix(module):
    for prefix in ("model.diffusion_model.", "diffusion_model.", "model.", "lora."):
        if module.startswith(prefix):
            return module[len(prefix):]
    return module


def collect(tensors):
    """module -> {"A": tensor, "B": tensor}."""
    modules = {}
    for name, tensor in tensors.items():
        module = module_of(name)
        if module is None:
            continue
        base = strip_prefix(module)
        slot = "A" if name.endswith(".lora_A.weight") else "B"
        modules.setdefault(base, {})[slot] = tensor
    return modules


def merge_attention(modules):
    """Fuse the split q/k/v adapters per layer into one qkv adapter."""
    fused = {}
    for base in list(modules):
        match = ATTENTION.match(base)
        if match is None:
            continue
        layer = match.group(1)
        fused.setdefault(layer, {})[match.group(2)] = modules.pop(base)
    for layer, parts in fused.items():
        if set(parts) != {"to_q", "to_k", "to_v"}:
            raise SystemExit(f"layer {layer}: expected to_q, to_k and to_v, got {sorted(parts)}")
        ranks = {parts[k]["A"].shape[0] for k in parts}
        ins = {parts[k]["A"].shape[1] for k in parts}
        if len(ranks) != 1 or len(ins) != 1:
            raise SystemExit(f"layer {layer}: mismatched ranks {ranks} or input dims {ins}")
        rank = ranks.pop()
        # The fused weight stacks its rows q, then k, then v, so the merged
        # adapter is the block product of the three split ones: the downs are
        # stacked along their rank axis and each up lands in the block of its
        # own rank rows, so up_fused [out, 3*rank] @ down_fused [3*rank, in]
        # reproduces the stacked q, k and v deltas.
        down = torch.cat([parts[k]["A"] for k in ("to_q", "to_k", "to_v")], dim=0)
        ups = [parts[k]["B"] for k in ("to_q", "to_k", "to_v")]
        up = torch.zeros(sum(u.shape[0] for u in ups), 3 * rank, dtype=ups[0].dtype)
        row = 0
        for index, part in enumerate(ups):
            up[row:row + part.shape[0], index * rank:(index + 1) * rank] = part
            row += part.shape[0]
        modules[f"{layer}.attention.qkv"] = {"A": down, "B": up}
    return modules


def convert(tensors, dtype):
    modules = merge_attention(collect(tensors))
    out = {}
    for base, pair in modules.items():
        if "A" not in pair or "B" not in pair:
            raise SystemExit(f"{base}: missing lora_A or lora_B")
        target = OUTPUT.match(base)
        name = f"{target.group(1)}.attention.out" if target else base
        out[f"lora.{name}.weight.lora_down"] = pair["A"].to(dtype)
        out[f"lora.{name}.weight.lora_up"] = pair["B"].to(dtype)
    return out


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    source = argv[0]
    target = argv[1] if len(argv) > 1 else os.path.splitext(source)[0] + ".sdcpp.safetensors"
    dtype = argv[2] if len(argv) > 2 else "f16"
    if not os.path.isfile(source):
        print(f"not a file: {source}")
        return 1

    target_dtype = {"f16": torch.float16, "f32": torch.float32, "bf16": torch.bfloat16}[dtype]
    tensors = load_file(source)
    converted = convert(tensors, target_dtype)

    metadata = {}
    try:
        from safetensors import safe_open
        with safe_open(source, framework="pt") as handle:
            metadata = handle.metadata() or {}
    except Exception:
        pass
    # sd.cpp falls back to a file-wide alpha when no tensor carries one, so a
    # stale alpha in the metadata would rescale every adapter.
    metadata = {k: v for k, v in metadata.items() if "alpha" not in k.lower()}

    save_file(converted, target, metadata=metadata)
    print(f"{source} -> {target}")
    print(f"  {len(converted)} LoRA tensors written, dtype {dtype}")
    fused = sum(1 for k in converted if ".attention.qkv." in k)
    print(f"  {fused // 2} attention modules merged into the fused qkv adapter")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
