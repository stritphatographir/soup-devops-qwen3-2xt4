"""Quantize only the untied Qwen3-8B output head on CPU.

python bench/quant_lm_head.py /path/to/Intel-or-mixed-checkpoint /path/to/new-checkpoint

Accepts the indexed Intel AutoRound and mixed GPTQ checkpoints with a
dedicated lm_head.weight shard. Unmodified model shards are hard-linked when
possible (copied across filesystems). Treat both checkpoints as immutable.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP = 128
OVERRIDE = {"bits": 8, "group_size": GROUP, "sym": True}
HEAD = "lm_head.weight"


def configure(quant):
    if quant.get("sym") is not True or quant.get("group_size") != GROUP:
        raise ValueError("Expected symmetric group-128 body weights")
    if quant.get("quant_method") == "auto-round":
        if quant.get("packing_format") != "auto_round:auto_gptq":
            raise ValueError("Expected Intel GPTQ packing")
        extra = dict(quant.get("extra_config") or {})
        extra["lm_head"] = {**extra.get("lm_head", {}), **OVERRIDE}
        quant["extra_config"] = extra
    elif quant.get("quant_method") == "gptq":
        if quant.get("checkpoint_format", "gptq") != "gptq" or quant.get("desc_act", False):
            raise ValueError("Expected GPTQ v1 and static ordering")
        quant["lm_head"] = True
        # vLLM applies the first matching rule. Keep all body rules in order.
        rules = quant.get("dynamic") or {}
        quant["dynamic"] = {"^lm_head$": OVERRIDE.copy(),
                            **{rule: value for rule, value in rules.items() if rule != "^lm_head$"}}
        modules = quant.get("modules_in_block_to_quantize")
        if modules:
            modules.append(["lm_head"] if isinstance(modules[0], list) else "lm_head")
    else:
        raise ValueError("Unsupported checkpoint method")


def fit_groups(weights):
    """Fit each row/group independently. Score the actual rounded FP16 dequant."""
    weights = weights.float()
    if not torch.isfinite(weights).all():
        raise ValueError("Non-finite source head")
    # Positive and negative endpoints need different denominators for [-128,127].
    scale = torch.maximum(weights.amax(-1) / 127, -weights.amin(-1) / 128)
    scale = torch.where(scale == 0, 1.0, scale).clamp_min_(2.0**-24).half()
    if not torch.isfinite(scale).all():
        raise ValueError("Head scales cannot be stored in FP16")

    def evaluate(s):
        code = (weights / s.float().unsqueeze(-1)).round_().clamp_(-128, 127)
        reconstructed = (code * s.float().unsqueeze(-1)).half().float()
        error = (reconstructed - weights).square_().sum(-1)
        return code, error

    code, error = evaluate(scale)
    initial_error = error.sum(dtype=torch.float64).item()
    # Alternate nearest-code assignment and least-squares scaling. Keep each
    # group's old solution if FP16 rounding makes the new candidate worse.
    for _ in range(3):
        optimum = (weights * code).sum(-1) / code.square().sum(-1).clamp_min_(1)
        trial = torch.where(optimum > 0, optimum, scale).clamp_min_(2.0**-24).half()
        trial_code, trial_error = evaluate(trial)
        better = trial_error < error
        scale = torch.where(better, trial, scale)
        code = torch.where(better.unsqueeze(-1), trial_code, code)
        error = torch.where(better, trial_error, error)
    return code.to(torch.int32), scale, initial_error, error.sum(dtype=torch.float64).item()


def pack_head(weight):
    vocab, hidden = weight.shape
    if hidden % GROUP or vocab % 4:
        raise ValueError("Head dimensions do not match group-128 GPTQ packing")
    packed = torch.empty((hidden // 4, vocab), dtype=torch.int32)
    scales = torch.empty((hidden // GROUP, vocab), dtype=torch.float16)
    total_squared = initial_error = final_error = 0.0
    for start in range(0, vocab, 256):
        end = min(start + 256, vocab)
        # Both serving presets load the original BF16/FP16 head as FP16.
        block = weight[start:end].half().float()
        codes, scale, initial, final = fit_groups(block.reshape(end - start, -1, GROUP))
        unsigned = (codes + 128).reshape(end - start, hidden // 4, 4)
        words = unsigned[..., 0] | (unsigned[..., 1] << 8)
        words |= (unsigned[..., 2] << 16) | (unsigned[..., 3] << 24)
        packed[:, start:end] = words.T
        scales[:, start:end] = scale.T
        total_squared += block.square().sum(dtype=torch.float64).item()
        initial_error += initial
        final_error += final
    # GPTQ v1 stores zero point minus one, packed on the output dimension.
    zeros = torch.full((hidden // GROUP, vocab // 4), 0x7F7F7F7F, dtype=torch.int32)
    tensors = {"lm_head.qweight": packed, "lm_head.scales": scales, "lm_head.qzeros": zeros}
    denom = max(total_squared, 1e-300)
    metrics = {"relative_rmse": math.sqrt(final_error / denom),
               "minmax_relative_rmse": math.sqrt(initial_error / denom)}
    return tensors, metrics


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(source, dest):
    source, dest = source.resolve(), dest.resolve()
    if not source.is_dir() or dest.exists() or dest.is_relative_to(source):
        raise ValueError("Need an existing input and a new output outside that input")
    config = json.loads((source / "config.json").read_text())
    if (config.get("model_type"), config.get("vocab_size"), config.get("hidden_size"),
            config.get("tie_word_embeddings")) != ("qwen3", 151936, 4096, False):
        raise ValueError("Expected Qwen3-8B with its untied output head")
    quant = config["quantization_config"]
    configure(quant)
    index_name = "model.safetensors.index.json"
    index = json.loads((source / index_name).read_text())
    weight_map = index["weight_map"]
    shard = weight_map[HEAD]
    filenames = set(weight_map.values())
    if any(Path(f).name != f or not (source / f).is_file() for f in filenames):
        raise ValueError("Missing or invalid indexed shard")
    if any(name != HEAD and (target == shard or name.startswith("lm_head."))
           for name, target in weight_map.items()):
        raise ValueError("Expected a dedicated unquantized output-head shard")
    if set(p.name for p in source.glob("*.safetensors")) != filenames:
        raise ValueError("Unindexed safetensors shards in input")

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".head-w8-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        with safe_open(source / shard, framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {HEAD}:
                raise ValueError("Unexpected tensors in output-head shard")
            weight = handle.get_tensor(HEAD)
            if tuple(weight.shape) != (151936, 4096) or weight.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError("Invalid output head shape or dtype")
            tensors, metrics = pack_head(weight)
            payload = sum(t.numel() * t.element_size() for t in tensors.values())
            original_bytes = weight.numel() * weight.element_size()
            save_file(tensors, stage / shard, metadata=handle.metadata())
        del weight_map[HEAD]
        weight_map.update(dict.fromkeys(tensors, shard))
        index["metadata"]["total_size"] += payload - original_bytes
        write_json(stage / index_name, index)
        write_json(stage / "config.json", config)
        for path in source.iterdir():
            name = path.name
            if name.startswith(".") or name in (shard, index_name, "config.json"):
                continue
            if name in ("quantization_config.json", "quantize_config.json"):
                mirror = json.loads(path.read_text())
                configure(mirror)
                write_json(stage / name, mirror)
            elif name in filenames:
                try:
                    os.link(path.resolve(), stage / name)
                except OSError:
                    shutil.copyfile(path, stage / name)
            elif path.is_file():
                shutil.copy2(path, stage / name)
            elif path.is_dir():
                shutil.copytree(path, stage / name)
        stage.rename(dest)
    return {**metrics, "input_head_bytes": original_bytes, "output_head_bytes": payload,
            "weight_and_scale_bytes_per_rank": (payload - tensors["lm_head.qzeros"].nbytes) // 2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    print(json.dumps(prepare(args.source, args.destination), indent=2))
