"""Private vLLM 0.34.0 experiment for the pinned Red Hat Qwen3-8B EAGLE3 head.

    python eagle_cache_only.py install /tmp/eagle-cache-plugin
    PYTHONPATH=/tmp/eagle-cache-plugin SOUP_EAGLE_CACHE=verify python serve.py
    PYTHONPATH=/tmp/eagle-cache-plugin SOUP_EAGLE_CACHE=fast python serve.py

Verify runs the candidate against live traffic. Only stock writes the live KV.
Fast runs the same check for each stock graph descriptor and batch type
before enabling that case. Either rank can disable the optimization
for the rest of the process on a mismatch. An unset mode keeps stock behavior.
"""
import argparse
import hashlib
import inspect
import logging
import os
from pathlib import Path
import shutil
import textwrap

LOG = logging.getLogger("vllm.soup_eagle_cache")
PROPOSER_SHA = "f172b47b9c98a74ecc318dcfaeb855b0dc3941d13ff9aa9b878ed95e2ff88ec8"
HEAD_CONFIG_SHA = "84870e0313ac492b78fd0d96de0f1e2958c230a32ca47d0295158f9d3c21981a"
HEAD_WEIGHTS_SHA = "ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a"


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _eligible_layer(owner):
    import torch
    from vllm.model_executor.models.llama import LlamaAttention
    from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    config = owner.vllm_config
    parallel = config.parallel_config
    head = owner.model
    target = config.model_config.hf_config
    if (owner.method != "eagle3" or type(head) is not Eagle3LlamaForCausalLM
            or parallel.tensor_parallel_size != 2 or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1 or parallel.decode_context_parallel_size != 1
            or owner.pcp_manager is not None or owner.supports_mm_inputs
            or owner.enable_adaptive_verification or config.kv_transfer_config is not None
            or getattr(target, "model_type", None) != "qwen3"
            or (target.num_hidden_layers, target.hidden_size, target.intermediate_size,
                target.num_attention_heads, target.num_key_value_heads, target.vocab_size)
            != (36, 4096, 12288, 32, 8, 151936)
            or head.config.num_hidden_layers != 1 or config.model_config.dtype != torch.float16
            or torch.cuda.get_device_capability(owner.device) != (7, 5)):
        return None
    layer = head.model.layers[0]
    attention = layer.self_attn
    engine = attention.attn
    if (type(attention) is not LlamaAttention or type(engine.impl) is not TritonAttentionImpl
            or engine.kv_sharing_target_layer_name is not None
            or engine.attn_backend.forward_includes_kv_cache_update
            or engine.kv_cache_dtype not in ("auto", "float16")
            or owner.draft_attn_layer_names != {engine.layer_name}
            or (layer.layer_idx, attention.num_heads, attention.num_kv_heads,
                attention.head_dim) != (0, 16, 4, 128)):
        return None
    # The serving launcher downloads the full pinned snapshot to a local dir.
    directory = Path(config.speculative_config.draft_model_config.model)
    try:
        if (_digest(directory / "config.json") != HEAD_CONFIG_SHA
                or _digest(directory / "model.safetensors") != HEAD_WEIGHTS_SHA):
            return None
    except OSError:
        return None
    return layer


def _write(owner, layer, count, cache, slots, metadata, mappings):
    """Use the same inputs, modules and cache writer as llama_eagle3.py."""
    import torch
    from vllm.forward_context import BatchDescriptor, set_forward_context

    ids = owner.input_buffers.input_ids[:count]
    positions = owner.input_buffers.positions[:count]
    hidden = owner.hidden_states[:count]
    with set_forward_context(
        metadata, owner.vllm_config, num_tokens=count,
        batch_descriptor=BatchDescriptor(num_tokens=count), slot_mapping=mappings,
    ):
        embedding = layer.input_layernorm(owner.model.model.embed_input_ids(ids))
        hidden, _ = layer._residual_norm(hidden_states=hidden)
        attention = layer.self_attn
        projected, _ = attention.qkv_proj(torch.cat((embedding, hidden), dim=-1))
        q, k, v = projected.split((attention.q_size, attention.kv_size, attention.kv_size), -1)
        _, k = attention.rotary_emb(positions, q, k)
        engine = attention.attn
        k = k.view(-1, engine.num_kv_heads, engine.head_size)
        v = v.view(-1, engine.num_kv_heads, engine.head_size_v)
        engine.impl.do_kv_cache_update(engine, k, v, cache, slots)


def _before(owner, batch, desc, metadata, mappings):
    import torch

    layer = owner._soup_cache_layer
    if layer is None or not isinstance(mappings, dict) or not isinstance(metadata, dict):
        return False, None
    name = layer.self_attn.attn.layer_name
    slots = mappings.get(name)
    cache = layer.self_attn.attn.kv_cache
    if (slots is None or name not in metadata or slots.ndim != 1
            or slots.numel() > desc.num_tokens or slots.numel() < batch.num_tokens
            or cache.ndim != 4 or cache.shape[1] != 4 or cache.shape[-1] != 256
            or cache.dtype != torch.float16):
        return False, None
    if desc.num_ubatches != 1 or desc.num_active_loras or batch.fast_prefill is not None:
        return False, None
    prefill_count = int(batch.is_prefilling_np[:batch.num_reqs].sum())
    kind = ("decode" if prefill_count == 0 else
            "prefill" if prefill_count == batch.num_reqs else "mixed")
    key = (desc, kind)
    if owner._soup_cache_mode == "fast" and key in owner._soup_cache_checked:
        _write(owner, layer, desc.num_tokens, cache, slots, metadata, mappings)
        return True, None

    # Verify the actual backend write without modifying live or shared pages.
    # One shadow layer costs about 146 MiB/rank at the 74,752-token preset.
    scratch = torch.empty_like(cache)
    touched = slots[slots >= 0].unique()
    blocks = touched // cache.shape[2]
    offsets = touched % cache.shape[2]
    scratch[blocks, :, offsets, :] = float("nan")
    _write(owner, layer, desc.num_tokens, scratch, slots, metadata, mappings)
    sample = scratch[blocks, :, offsets, :].contiguous()
    return False, (key, blocks, offsets, sample)


def _after(owner, batch, pending):
    import torch
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    key, blocks, offsets, sample = pending
    cache = owner._soup_cache_layer.self_attn.attn.kv_cache
    reference = cache[blocks, :, offsets, :].contiguous()
    mismatch = (sample.view(torch.int16) != reference.view(torch.int16)).any().int()
    # Both TP ranks must make the same decision. The full head uses two
    # collectives after the KV write, and the short path uses neither.
    dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=get_tp_group().device_group)
    if mismatch.item():
        owner._soup_cache_layer = None
        owner._soup_cache_last_ids.clear()
        LOG.warning("EAGLE cache mismatch on %s. Stock served this step and will serve subsequent steps.", key)
        return
    if owner._soup_cache_mode == "verify" and blocks.numel():
        owner._soup_cache_last_ids = set(batch.req_ids)
    if key not in owner._soup_cache_checked:
        LOG.info("EAGLE cache match: kind=%s shape=%s slots=%d", key[1], key[0], blocks.numel())
    if blocks.numel():
        owner._soup_cache_checked.add(key)


def _modified(source):
    # Insert after the original hidden-state combine, ID/position shift,
    # padding, and *draft-specific* metadata/slot-map construction.
    anchor = """    self.on_prefill_begin(num_reqs)
    if prefill_batch_desc.cg_mode == CUDAGraphMode.FULL:"""
    replacement = """    self.on_prefill_begin(num_reqs)
    handled, comparison = False, None
    if (num_speculative_tokens == 0 and not dummy_run and not is_profile
            and not skip_attn_for_dummy_run and mm_inputs is None
            and getattr(self, "_soup_cache_layer", None) is not None):
        handled, comparison = _soup_before(
            self, input_batch, prefill_batch_desc, attn_metadata, slot_mappings,
        )
    if handled:
        pass
    elif prefill_batch_desc.cg_mode == CUDAGraphMode.FULL:"""
    end = "    self.on_prefill_end(num_reqs)"
    if source.count(anchor) != 1 or source.count(end) != 1:
        raise ValueError("Pinned proposer boundary not found")
    after = """    self.on_prefill_end(num_reqs)
    if comparison is not None:
        _soup_after(self, input_batch, comparison)
    elif (num_speculative_tokens > 0 and not dummy_run and not is_profile
            and getattr(self, "_soup_cache_last_ids", None)
            and not self._soup_cache_transition_logged
            and self._soup_cache_last_ids.intersection(input_batch.req_ids)):
        _soup_log.info("EAGLE stock drafting resumed for a request with verified K=0 cache.")
        self._soup_cache_transition_logged = True"""
    return source.replace(anchor, replacement).replace(end, after)


def register():
    mode = os.environ.get("SOUP_EAGLE_CACHE", "")
    if not mode:
        return
    if mode not in ("verify", "fast"):
        raise ValueError("SOUP_EAGLE_CACHE must be verify or fast")
    from importlib.metadata import version
    if version("vllm") != "0.34.0":
        LOG.warning("EAGLE cache experiment disabled for this vLLM version.")
        return
    from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as module

    if _digest(Path(module.__file__)) != PROPOSER_SHA:
        LOG.warning("EAGLE cache experiment disabled for modified proposer source.")
        return
    if "_soup_cache_registered" in EagleSpeculator.__dict__:
        return
    original = EagleSpeculator.propose
    namespace = dict(vars(module), _soup_before=_before, _soup_after=_after, _soup_log=LOG)
    source = _modified(textwrap.dedent(inspect.getsource(original)))
    exec(compile(source, module.__file__, "exec"), namespace)
    EagleSpeculator.propose = namespace["propose"]
    load = EagleSpeculator.load_model

    def load_model(owner, target_model):
        load(owner, target_model)
        layer = _eligible_layer(owner)
        if owner.vllm_config.parallel_config.tensor_parallel_size == 2:
            import torch
            import torch.distributed as dist
            from vllm.distributed import get_tp_group
            agreed = torch.tensor(int(layer is not None), device=owner.device)
            dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=get_tp_group().device_group)
            if not agreed.item():
                layer = None
        owner._soup_cache_layer = layer
        owner._soup_cache_mode = mode
        owner._soup_cache_checked = set()
        owner._soup_cache_last_ids = set()
        owner._soup_cache_transition_logged = False
        LOG.info("EAGLE cache experiment: mode=%s eligible=%s", mode, layer is not None)

    EagleSpeculator.load_model = load_model
    EagleSpeculator._soup_cache_registered = True


def install(directory):
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, directory / "eagle_cache_only.py")
    metadata = directory / "soup_eagle_cache-1.dist-info"
    metadata.mkdir(exist_ok=True)
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: soup-eagle-cache\nVersion: 1\n")
    (metadata / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nsoup_eagle_cache = eagle_cache_only:register\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["install"])
    parser.add_argument("directory", type=Path)
    install(parser.parse_args().directory)
