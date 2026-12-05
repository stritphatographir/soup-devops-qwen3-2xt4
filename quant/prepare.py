"""Build the Qwen3-8B mixed W4/W8 checkpoint. See README_quant.md for the environment."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

BASE = "Qwen/Qwen3-8B"
BASE_REV = "b968826d9c46dd6066d109eabc6255188de91218"
CHAT_REV = "8049631c405ae6576f93f445c6b8166f76f5505a"
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
PROTECTED = {0, 1, 6, 16, 34, 35}
SEED = 2026
LENGTH = 1024
PER_SOURCE = 256


def calibration(tokenizer):
    chats = load_dataset(
        "HuggingFaceH4/ultrachat_200k",
        revision=CHAT_REV,
        split="train_sft",
        streaming=True,
    ).shuffle(seed=SEED, buffer_size=4096)
    samples = []
    for row in chats.take(PER_SOURCE):
        ids = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
            truncation=True,
            max_length=LENGTH,
        )
        samples.append(ids)
    if len(samples) != PER_SOURCE:
        raise ValueError("Incomplete UltraChat training split")

    wiki = load_dataset(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1",
        revision=WIKI_REV,
        split="train",
        streaming=True,
    ).shuffle(seed=SEED, buffer_size=8192)
    buffer = []
    for row in wiki:
        paragraph = row["text"].strip()
        if len(paragraph) < 160:
            continue
        buffer.extend(tokenizer.encode(paragraph, add_special_tokens=False))
        buffer.append(tokenizer.eos_token_id)
        while len(buffer) >= LENGTH and len(samples) < 2 * PER_SOURCE:
            samples.append(buffer[:LENGTH])
            del buffer[:LENGTH]
        if len(samples) == 2 * PER_SOURCE:
            break
    if len(samples) != 2 * PER_SOURCE:
        raise ValueError("Incomplete WikiText training split")
    random.Random(SEED).shuffle(samples)
    digest = hashlib.sha256(
        json.dumps(samples, separators=(",", ":")).encode()
    ).hexdigest()
    print(
        f"Calibration: {len(samples)} sequences, {sum(map(len, samples))} tokens, SHA256 {digest}"
    )
    return Dataset.from_dict(
        {"input_ids": samples, "attention_mask": [[1] * len(s) for s in samples]}
    )


def make_recipe(model):
    groups = {4: [], 8: []}
    shapes = {}
    for i, layer in enumerate(model.model.layers):
        for suffix, module in layer.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            name = f"model.layers.{i}.{suffix}"
            bits = (
                4
                if i not in PROTECTED and suffix in ("mlp.gate_proj", "mlp.up_proj")
                else 8
            )
            groups[bits].append(name)
            shapes[name] = (module.out_features, module.in_features, bits)
    if (len(groups[4]), len(groups[8])) != (60, 192):
        raise ValueError("Unexpected Qwen3-8B projection count")
    config_groups = {}
    for bits, targets in groups.items():
        weights = {
            "num_bits": bits,
            "type": "int",
            "strategy": "group",
            "group_size": 128,
            "symmetric": True,
        }
        if bits == 4:
            weights.update(
                observer="memoryless_mse",
                observer_kwargs={"norm": 2.0, "grid": 100, "maxshrink": 0.2},
            )
        config_groups[f"w{bits}"] = {"targets": targets, "weights": weights}
    return GPTQModifier(
        config_groups=config_groups,
        ignore=["lm_head"],
        actorder="weight",
        block_size=128,
        dampening_frac=0.01,
    ), shapes


def check_export(path, shapes):
    config = json.loads((path / "config.json").read_text())["quantization_config"]
    exported = {}
    for group in config["config_groups"].values():
        w = group["weights"]
        if (group.get("format") or config.get("format")) != "pack-quantized" or (
            w["group_size"] != 128
            or not w["symmetric"]
            or w.get("actorder") not in ("weight", "static", None)
            or group.get("input_activations")
            or group.get("output_activations")
        ):
            raise ValueError(
                "Unexpected compressed-tensors format or activation scheme"
            )
        exported.update(dict.fromkeys(group["targets"], w["num_bits"]))
    if exported != {name: bits for name, (_, _, bits) in shapes.items()}:
        raise ValueError("Exported config targets differ from the recipe")
    headers = {}
    for shard in path.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():  # noqa: SIM118 -- safetensors exposes keys()
                view = tensors.get_slice(key)
                headers[key] = (view.get_shape(), view.get_dtype())
    for name, (n, k, bits) in shapes.items():
        if headers.get(name + ".weight_packed") != ([n, k * bits // 32], "I32"):
            raise ValueError(f"Bad packed weight: {name}")
        if headers.get(name + ".weight_scale") != ([n, k // 128], "F16"):
            raise ValueError(f"Bad scale: {name}")
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        if headers.get(key) != ([151936, 4096], "F16"):
            raise ValueError(f"Expected dense FP16: {key}")
    if any(key.endswith("g_idx") for key in headers):
        raise ValueError("Unexpected runtime group indices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    destination = parser.parse_args().out.resolve()
    if destination.exists():
        parser.error(f"Output path already exists: {destination}")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    dataset = calibration(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, dtype=torch.float16
    )
    recipe, shapes = make_recipe(model.eval())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        oneshot(
            model=model,
            processor=tokenizer,
            dataset=dataset,
            recipe=recipe,
            pipeline="sequential",
            sequential_targets=["Qwen3DecoderLayer"],
            sequential_offload_device="cpu",
            batch_size=1,
            max_seq_length=LENGTH,
            num_calibration_samples=len(dataset),
            shuffle_calibration_samples=False,
            pad_to_max_length=False,
            save_compressed=True,
            output_dir=str(stage),
        )
        check_export(stage, shapes)
        saved = AutoTokenizer.from_pretrained(stage)
        prompt = [{"role": "user", "content": "What is two plus two?"}]
        options = {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        if saved.apply_chat_template(
            prompt, **options
        ) != tokenizer.apply_chat_template(prompt, **options):
            raise ValueError("Saved tokenizer changed the non-thinking chat template")
        license_file = hf_hub_download(BASE, "LICENSE", revision=BASE_REV)
        (stage / "LICENSE").write_bytes(Path(license_file).read_bytes())
        stage.rename(destination)
    print(f"Verified 252 packed projections and saved {destination}")


if __name__ == "__main__":
    main()
