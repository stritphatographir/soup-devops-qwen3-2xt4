"""Compose mixed W4/W8 Qwen3-8B on CPU.

Build the 30 W4 / six W8 blocks from the original Qwen and Intel releases:
    python bench/quant_candidate.py --from-qwen OUTPUT
Use --qwen-dir DIR and --intel-shard FILE for already downloaded inputs.
Rebuild environment: Python 3.11, torch 2.15.0+cpu, safetensors 0.8.0,
huggingface_hub 2.6.0.

Historical build from Yan Kudashov's version 1 RTN8 checkpoint:
    python bench/quant_candidate.py RTN8_DIR OUTPUT --profile whole-blocks
Omitting --profile in this historical form retains the 60-projection gate-up profile.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

RTN8 = "yankudashov/soup-qwen3-8b-rtn8/versions/1"
QWEN = "Qwen/Qwen3-8B"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
QWEN_SOURCE = f"{QWEN}@{QWEN_REVISION}"
RTN8_RECIPE = (
    "https://www.kaggle.com/code/yankudashov/soup-qwen3-8b-rtn8-preparation"
    "?scriptVersionId=377126954"
)
QWEN_SHA = {
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "model-00001-of-00005.safetensors": "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f",
    "model-00002-of-00005.safetensors": "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282",
    "model-00003-of-00005.safetensors": "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836",
    "model-00004-of-00005.safetensors": "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a",
    "model-00005-of-00005.safetensors": "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff",
}
INTEL = "Intel/Qwen3-8B-int4-AutoRound"
REVISION = "f2dad8d2c5d7e118b345ef6aa83576c7c555c8a1"
INTEL_SHARD = "model-00001-of-00002.safetensors"
INTEL_SHA = "f4f49f4ea2473ff13afedcbbbc85da062b1f088c523db2b01842b5d8313ce4c8"
RTN8_SHA = {
    "int8-00.safetensors": "f3a5147a10441ef2ce8689e4f1094ad1caf85d34d26a891f78610cd861782738",
    "int8-01.safetensors": "c6e208a12871270c0a4ffa7b045671efd21e98c2acf230466350509bb3361f52",
    "int8-02.safetensors": "ebb0bb0769d32fedaf524e1f3bbad8971210832c9c76dfd1b2aaa7b7e1adb56c",
    "int8-03.safetensors": "c611680eac8829dfaca8ce76e159724fa41162fcc72cbffc1850e83a69180622",
    "int8-04.safetensors": "809139fa29eecae258414ecea27ad69d71b42ec832b426a5c8bed8ad50d6b1c3",
}
W4_BLOCKS = sorted(set(range(36)) - {0, 1, 6, 16, 34, 35})
# vLLM names the fused gate/up kernel gate_up_proj. Exporters use separate names.
BLOCK_PATTERN = r"model\.layers\.(?:" + "|".join(map(str, W4_BLOCKS)) + r")\."
GATE_UP = ("mlp.gate_proj", "mlp.up_proj")
ALL_PROJECTIONS = (
    *GATE_UP,
    "mlp.down_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
PROFILES = {
    "gate-up": (GATE_UP, BLOCK_PATTERN + r"mlp\.(?:gate|up|gate_up)_proj$"),
    "whole-blocks": (
        ALL_PROJECTIONS,
        BLOCK_PATTERN
        + r"(?:mlp\.(?:gate|up|gate_up|down)|self_attn\.(?:q|k|v|qkv|o))_proj$",
    ),
}
COPY_FILES = (
    "LICENSE",
    "README.Soup.md",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
)


def check_sha(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def pack_rtn8(weight):
    """Implement Yan Kudashov's symmetric RTN8 recipe in output-row chunks."""
    rows, cols = weight.shape
    packed = torch.empty((cols // 4, rows), dtype=torch.int32)
    scales = torch.empty((cols // 128, rows), dtype=torch.float16)
    for start in range(0, rows, 256):
        stop = min(start + 256, rows)
        groups = weight[start:stop].float().reshape(stop - start, cols // 128, 128)
        # The reference recipe rounds scales to FP16 *before* weight division.
        scale = (groups.abs().amax(-1) / 127).clamp_min_(2**-24).half()
        values = groups.div_(scale.float().unsqueeze(-1)).round_().clamp_(-127, 127)
        lanes = values.to(torch.int32).add_(128).reshape(stop - start, cols // 4, 4)
        words = (
            lanes[..., 0]
            | (lanes[..., 1] << 8)
            | (lanes[..., 2] << 16)
            | (lanes[..., 3] << 24)
        )
        packed[:, start:stop] = words.T
        scales[:, start:stop] = scale.T
    # GPTQ v1 stores the implicit zero point minus one.
    zeros = torch.full((cols // 128, rows // 4), 0x7F7F7F7F, dtype=torch.int32)
    return {"qweight": packed, "qzeros": zeros, "scales": scales}


def compose_from_qwen(base, intel, out, profile):
    """Build from two public inputs. Hash local and downloaded files alike."""
    for name, sha in QWEN_SHA.items():
        if not name.endswith(".safetensors"):
            check_sha(base / name, sha)
    check_sha(intel, INTEL_SHA)
    source_map = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    index = {"metadata": {"total_size": 0}, "weight_map": {}}
    _, rule = PROFILES[profile]
    with safe_open(intel, framework="pt", device="cpu") as w4:
        for i, shard in enumerate(sorted(set(source_map.values()))):
            check_sha(base / shard, QWEN_SHA[shard])
            filename = f"int8-{i:02d}.safetensors"
            tensors = {}
            with safe_open(base / shard, framework="pt", device="cpu") as source:
                for name in sorted(source.keys()):
                    prefix = name.removesuffix(".weight")
                    if re.fullmatch(rule, prefix):
                        for suffix in ("qweight", "qzeros", "scales"):
                            key = f"{prefix}.{suffix}"
                            tensors[key] = w4.get_tensor(key)
                    elif prefix.endswith("_proj"):
                        for suffix, data in pack_rtn8(source.get_tensor(name)).items():
                            tensors[f"{prefix}.{suffix}"] = data
                    else:
                        tensors[name] = source.get_tensor(name).half()
            save_file(tensors, out / filename, metadata={"format": "pt"})
            index["weight_map"].update(dict.fromkeys(tensors, filename))
            index["metadata"]["total_size"] += sum(t.nbytes for t in tensors.values())
            del tensors
            print(f"Wrote {filename} from {shard}", flush=True)
    config = json.loads((base / "config.json").read_text())
    config["torch_dtype"] = "float16"
    config["quantization_config"] = {
        "quant_method": "gptq",
        "bits": 8,
        "group_size": 128,
        "desc_act": False,
        "sym": True,
        "lm_head": False,
        "checkpoint_format": "gptq",
    }
    write_checkpoint_metadata(base, out, config, index, profile, from_qwen=True)


def compose(base, intel, out, profile):
    projections, rule = PROFILES[profile]
    expected = {
        f"model.layers.{n}.{p}.{s}"
        for n in W4_BLOCKS
        for p in projections
        for s in ("qweight", "qzeros", "scales")
    }
    # Match the immutable v1 tokenizer, model geometry, index and licence.
    metadata_hash = hashlib.sha256()
    for name in sorted((*COPY_FILES, "config.json", "model.safetensors.index.json")):
        digest = hashlib.sha256((base / name).read_bytes()).digest()
        metadata_hash.update(name.encode() + b"\0" + digest)
    if (
        metadata_hash.hexdigest()
        != "9815cd9fb5454d6a642247afe3df78f596c5f74d8fd415616bb26385f7e8a4ec"
    ):
        raise ValueError("RTN8 metadata does not match version 1")
    index = json.loads((base / "model.safetensors.index.json").read_text())
    config = json.loads((base / "config.json").read_text())
    quant = config["quantization_config"]
    required = {
        "quant_method": "gptq",
        "bits": 8,
        "group_size": 128,
        "sym": True,
        "desc_act": False,
        "lm_head": False,
    }
    if not all(quant.get(k) == v for k, v in required.items()):
        raise ValueError("Unexpected RTN8 format")
    if set(index["weight_map"].values()) != set(RTN8_SHA):
        raise ValueError("Unexpected RTN8 shards")
    replaced = set()
    total_size = 0
    check_sha(intel, INTEL_SHA)
    with safe_open(intel, framework="pt", device="cpu") as w4:
        for filename, sha in RTN8_SHA.items():
            path = base / filename
            check_sha(path, sha)
            with safe_open(path, framework="pt", device="cpu") as w8:
                names = {k for k, v in index["weight_map"].items() if v == filename}
                if set(w8.keys()) != names:
                    raise ValueError(f"Incorrect weight map for {filename}")
                tensors = {}
                for name in sorted(names):
                    prefix, suffix = name.rsplit(".", 1)
                    if re.fullmatch(rule, prefix):
                        tensor = w4.get_tensor(name)
                        # W4 packs twice as many weights or zero points per int32.
                        # Group 128 is unchanged, so the scale shape stays fixed.
                        shape = w8.get_slice(name).get_shape()
                        if suffix == "qweight":
                            shape[0] //= 2
                        elif suffix == "qzeros":
                            shape[1] //= 2
                            if not torch.all(tensor == 0x77777777):
                                raise ValueError(f"Unexpected W4 zero points: {name}")
                        dtype = torch.float16 if suffix == "scales" else torch.int32
                        if list(tensor.shape) != shape or tensor.dtype != dtype:
                            raise ValueError(f"Unexpected W4 tensor layout: {name}")
                        replaced.add(name)
                    else:
                        tensor = w8.get_tensor(name)
                    tensors[name] = tensor
                    total_size += tensor.nbytes
                save_file(tensors, out / filename, metadata={"format": "pt"})
                del tensors, tensor
            print(f"Wrote {filename} ({len(replaced)} W4 tensors so far)", flush=True)
    if replaced != expected:
        raise ValueError(f"Expected {len(expected) // 3} complete W4 projections")
    index["metadata"]["total_size"] = total_size
    write_checkpoint_metadata(base, out, config, index, profile, from_qwen=False)


def write_checkpoint_metadata(base, out, config, index, profile, *, from_qwen):
    projections, rule = PROFILES[profile]
    quant = config["quantization_config"]
    quant["dynamic"] = {rule: {"bits": 4}}
    modification = f"The {profile} profile uses Intel W4 for {len(projections) * len(W4_BLOCKS)} projections. "
    if from_qwen:
        modification += "Other projections use RTN8 from the original Qwen weights. All remaining tensors are FP16."
    else:
        modification += "All remaining tensors come from the RTN8 checkpoint."
    config["_soup_preparation"] = {
        "base": QWEN_SOURCE,
        "w8": QWEN_SOURCE if from_qwen else RTN8,
        "w4": f"{INTEL}@{REVISION}",
        "w4_calibration": "NeelNanda/pile-10k",
        "w8_calibration": None,
        "modified": modification,
    }
    for name in COPY_FILES:
        if name != "README.Soup.md" or not from_qwen:
            shutil.copyfile(base / name, out / name)
    if from_qwen:
        config["_soup_preparation"]["rtn8_recipe"] = RTN8_RECIPE
        (out / "README.Soup.md").write_text(
            f"# Derived Qwen3-8B checkpoint\n\nSource: {QWEN_SOURCE} (Apache-2.0).\n\n"
            f"The W8 conversion follows [Yan Kudashov's public RTN8 recipe]({RTN8_RECIPE}). "
            f"The original tested build used his published {RTN8} weights. "
            "This build computes W8 directly from the Qwen release.\n"
        )
    with (out / "README.Soup.md").open("a") as notice:
        notice.write(
            f"\nMixed checkpoint modification: {modification} "
            f"W4 tensors come from {INTEL} at {REVISION} (Apache-2.0).\n"
        )
    write_json(out / "model.safetensors.index.json", index)
    write_json(out / "config.json", config)
    write_json(out / "quantize_config.json", quant)
    print(f"Tensor payload: {index['metadata']['total_size']} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "rtn8", type=Path, nargs="?", help="historical RTN8 version 1 directory"
    )
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--from-qwen",
        action="store_true",
        help="compute W8 from the original Qwen weights",
    )
    parser.add_argument(
        "--qwen-dir", type=Path, help="use a local pinned Qwen snapshot"
    )
    parser.add_argument("--intel-shard", type=Path)
    parser.add_argument("--profile", choices=PROFILES)
    args = parser.parse_args()
    if args.from_qwen == bool(args.rtn8) or (args.qwen_dir and not args.from_qwen):
        parser.error(
            "use either RTN8_DIR OUTPUT or --from-qwen OUTPUT [--qwen-dir DIR]"
        )
    dest = args.out.resolve()
    if dest.exists():
        parser.error(f"Output exists: {dest}")
    intel = args.intel_shard or Path(
        hf_hub_download(INTEL, INTEL_SHARD, revision=REVISION)
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".quant-") as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        if args.from_qwen:
            qwen = args.qwen_dir or Path(
                snapshot_download(
                    QWEN,
                    revision=QWEN_REVISION,
                    allow_patterns=list(QWEN_SHA),
                    max_workers=2,
                )
            )
            compose_from_qwen(qwen, intel, stage, args.profile or "whole-blocks")
        else:
            compose(args.rtn8, intel, stage, args.profile or "gate-up")
        stage.rename(dest)
