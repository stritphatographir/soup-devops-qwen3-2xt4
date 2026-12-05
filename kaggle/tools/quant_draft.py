"""Quantize RedHatAI/Qwen3-8B-speculator.eagle3 linear weights to GPTQ v1 W8 g128 on CPU.

Usage:
    python bench/quant_draft.py SOURCE_DIR OUTPUT_DIR

Strictly data-free RTN8 group-128 symmetric repack with 3-step least-squares
FP16 scale refinement (matching bench/quant_lm_head.py). Keeps embed_tokens,
RMSNorm weights, d2t, and t2d unquantized. Compatible with vLLM 0.34.0
AutoGPTQConfig + T4 Marlin + TP2 + EAGLE3 local argmax reduction.
"""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SOURCE_REPO = "RedHatAI/Qwen3-8B-speculator.eagle3"
SOURCE_REV = "08610ffa01dd9f16731fe8f627b85905b6aa51c4"
SOURCE_SHA = {
    "config.json": "84870e0313ac492b78fd0d96de0f1e2958c230a32ca47d0295158f9d3c21981a",
    "eagle3.py": "51a594450e6b67065e7902fbf50f550e294c9958703bead20d864f19612430b9",
    "model.safetensors": "ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a",
}

GROUP = 128
QUANT_LINEAR_WEIGHTS = (
    "fc.weight",
    "layers.0.self_attn.q_proj.weight",
    "layers.0.self_attn.k_proj.weight",
    "layers.0.self_attn.v_proj.weight",
    "layers.0.self_attn.o_proj.weight",
    "layers.0.mlp.gate_proj.weight",
    "layers.0.mlp.up_proj.weight",
    "layers.0.mlp.down_proj.weight",
    "lm_head.weight",
)
UNQUANT_FLOAT_WEIGHTS = (
    "embed_tokens.weight",
    "layers.0.hidden_norm.weight",
    "layers.0.input_layernorm.weight",
    "layers.0.post_attention_layernorm.weight",
    "norm.weight",
)
PASSTHROUGH_NONFLOAT = ("d2t", "t2d")

QUANT_CONFIG = {
    "quant_method": "gptq",
    "bits": 8,
    "group_size": GROUP,
    "desc_act": False,
    "sym": True,
    "lm_head": True,
    "checkpoint_format": "gptq",
    "modules_in_block_to_quantize": [
        "self_attn.qkv_proj",
        "self_attn.o_proj",
        "mlp.gate_up_proj",
        "mlp.down_proj",
        "model.fc",
        "lm_head",
    ],
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fit_groups(weights: torch.Tensor, bits: int = 8):
    """Fit each row/group independently. Score the actual rounded FP16 dequant."""
    weights = weights.float()
    if not torch.isfinite(weights).all():
        raise ValueError("Non-finite source weight")
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    scale = torch.maximum(weights.amax(-1) / qmax, -weights.amin(-1) / (-qmin))
    scale = torch.where(scale == 0, 1.0, scale).clamp_min_(2.0**-24).half()
    if not torch.isfinite(scale).all():
        raise ValueError("Scales cannot be stored in FP16")

    def evaluate(s: torch.Tensor):
        code = (weights / s.float().unsqueeze(-1)).round_().clamp_(qmin, qmax)
        reconstructed = (code * s.float().unsqueeze(-1)).half().float()
        error = (reconstructed - weights).square_().sum(-1)
        return code, error

    code, error = evaluate(scale)
    initial_error = error.sum(dtype=torch.float64).item()
    for _ in range(3):
        optimum = (weights * code).sum(-1) / code.square().sum(-1).clamp_min_(1)
        trial = torch.where(optimum > 0, optimum, scale).clamp_min_(2.0**-24).half()
        trial_code, trial_error = evaluate(trial)
        better = trial_error < error
        scale = torch.where(better, trial, scale)
        code = torch.where(better.unsqueeze(-1), trial_code, code)
        error = torch.where(better, trial_error, error)
    return code.to(torch.int32), scale, initial_error, error.sum(dtype=torch.float64).item()


def pack_linear(weight: torch.Tensor, bits: int = 8):
    rows, cols = weight.shape
    pack_factor = 32 // bits
    zero_point = 1 << (bits - 1)
    qzeros_fill = 0x7F7F7F7F if bits == 8 else 0x77777777
    if cols % GROUP or rows % pack_factor:
        raise ValueError(f"Weight shape {tuple(weight.shape)} does not match {bits}-bit group-{GROUP} GPTQ v1 packing")
    packed = torch.empty((cols // pack_factor, rows), dtype=torch.int32)
    scales = torch.empty((cols // GROUP, rows), dtype=torch.float16)
    total_squared = initial_error = final_error = 0.0
    for start in range(0, rows, 256):
        end = min(start + 256, rows)
        block = weight[start:end].half().float()
        codes, scale, initial, final = fit_groups(block.reshape(end - start, -1, GROUP), bits=bits)
        unsigned = (codes + zero_point).reshape(end - start, cols // pack_factor, pack_factor)
        words = torch.zeros((end - start, cols // pack_factor), dtype=torch.int32)
        for lane in range(pack_factor):
            words |= unsigned[..., lane] << (lane * bits)
        packed[:, start:end] = words.T
        scales[:, start:end] = scale.T
        total_squared += block.square().sum(dtype=torch.float64).item()
        initial_error += initial
        final_error += final
    zeros = torch.full((cols // GROUP, rows // pack_factor), qzeros_fill, dtype=torch.int32)
    denom = max(total_squared, 1e-300)
    metrics = {
        "bits": bits,
        "shape": [rows, cols],
        "relative_rmse": math.sqrt(final_error / denom),
        "minmax_relative_rmse": math.sqrt(initial_error / denom),
        "fp16_bytes": weight.numel() * 2,
        "quant_active_bytes": packed.nbytes + scales.nbytes,
    }
    return {"qweight": packed, "scales": scales, "qzeros": zeros}, metrics


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def build(source: Path, dest: Path, body_bits: int = 8, head_bits: int = 8) -> dict:
    source, dest = source.resolve(), dest.resolve()
    if not source.is_dir() or dest.exists() or dest.is_relative_to(source):
        raise ValueError("Need an existing input directory and a new output directory outside it")
    if body_bits not in (4, 8) or head_bits not in (4, 8):
        raise ValueError("body_bits and head_bits must be 4 or 8")

    for filename, expected in SOURCE_SHA.items():
        actual = sha256_file(source / filename)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {filename}: {actual} != {expected}")

    qcfg = json.loads(json.dumps(QUANT_CONFIG))
    if body_bits == 4:
        qcfg["bits"] = 4
        if head_bits == 8:
            qcfg["dynamic"] = {"^lm_head$": {"bits": 8, "group_size": GROUP, "sym": True}}
    elif head_bits == 4:
        qcfg["dynamic"] = {"^lm_head$": {"bits": 4, "group_size": GROUP, "sym": True}}

    config = json.loads((source / "config.json").read_text())
    config["torch_dtype"] = "float16"
    if isinstance(config.get("transformer_layer_config"), dict):
        config["transformer_layer_config"]["torch_dtype"] = "float16"
    config["quantization_config"] = qcfg
    config["_soup_preparation"] = {
        "source_repo": SOURCE_REPO,
        "source_rev": SOURCE_REV,
        "source_sha256": SOURCE_SHA,
        "method": f"data-free symmetric RTN{body_bits} (lm_head W{head_bits}) group-128 with 3-step least-squares FP16 scale refinement",
        "quantized_weights": list(QUANT_LINEAR_WEIGHTS),
        "calibration_data": None,
    }

    expected_keys = set(QUANT_LINEAR_WEIGHTS) | set(UNQUANT_FLOAT_WEIGHTS) | set(PASSTHROUGH_NONFLOAT)
    tensors = {}
    metrics = {}

    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as handle:
        found_keys = set(handle.keys())
        if found_keys != expected_keys:
            raise ValueError(f"Unexpected draft tensor set: diff={found_keys ^ expected_keys}")
        for name in sorted(found_keys):
            tensor = handle.get_tensor(name)
            if name in QUANT_LINEAR_WEIGHTS:
                prefix = name.removesuffix(".weight")
                bits = head_bits if name == "lm_head.weight" else body_bits
                packed, tensor_metrics = pack_linear(tensor, bits=bits)
                for suffix, value in packed.items():
                    tensors[f"{prefix}.{suffix}"] = value
                metrics[prefix] = tensor_metrics
            elif name in UNQUANT_FLOAT_WEIGHTS:
                tensors[name] = tensor.half()
            else:
                tensors[name] = tensor

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".draft-w{body_bits}-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        save_file(tensors, stage / "model.safetensors", metadata={"format": "pt"})
        write_json(stage / "config.json", config)
        write_json(stage / "quantize_config.json", qcfg)
        for name in ("eagle3.py", "generation_config.json", "README.md"):
            src = source / name
            if src.is_file():
                shutil.copy2(src, stage / name)
        (stage / "README.Soup.md").write_text(
            f"# Qwen3-8B EAGLE3 Draft (W{body_bits} body / W8 lm_head g128 RTN)\n\n"
            f"Derived from `{SOURCE_REPO}@{SOURCE_REV}` (Apache-2.0) by data-free symmetric "
            f"INT{body_bits} (and INT8 `lm_head`) group-128 GPTQ v1 repacking of the 9 linear weights. "
            "`embed_tokens`, norms, `d2t`, and `t2d` remain unquantized.\n"
        )
        hashes = {}
        lines = []
        for path in sorted(stage.iterdir()):
            if path.is_file():
                digest = sha256_file(path)
                hashes[path.name] = digest
                lines.append(f"{digest}  {path.name}")
        (stage / "runtime.sha256").write_text("\n".join(lines) + "\n")
        stage.rename(dest)

    total_fp16 = sum(m["fp16_bytes"] for m in metrics.values())
    total_q = sum(m["quant_active_bytes"] for m in metrics.values())
    return {
        "source_repo": SOURCE_REPO,
        "source_rev": SOURCE_REV,
        "body_bits": body_bits,
        "output": str(dest),
        "linear_fp16_bytes": total_fp16,
        "linear_quant_active_bytes": total_q,
        "linear_bytes_saved": total_fp16 - total_q,
        "per_tensor": metrics,
        "sha256": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--body-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--head-bits", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    summary = build(args.source, args.destination, body_bits=args.body_bits, head_bits=args.head_bits)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
