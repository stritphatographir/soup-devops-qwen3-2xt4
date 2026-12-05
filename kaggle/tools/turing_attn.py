"""Qwen FP16 decoder attention for vLLM 0.34.0 on Turing."""

from dataclasses import dataclass, replace
from typing import ClassVar

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right
from torch.nn.functional import scaled_dot_product_attention
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)


@dataclass
class PrefillRow:
    start: int
    stop: int
    kv_len: int
    pages: torch.Tensor


@dataclass
class DecodeSpan:
    start: int
    stop: int
    metadata: TritonAttentionMetadata


def _split_rows(metadata, starts, lengths, page_size):
    prefills = []
    decodes = []
    row = 0
    while row < len(lengths):
        start, stop = starts[row : row + 2]
        if stop - start == 1:
            first = row
            row += 1
            while row < len(lengths) and starts[row + 1] - starts[row] == 1:
                row += 1
            stop = starts[row]
            sub = replace(
                metadata,
                num_actual_tokens=stop - start,
                max_query_len=1,
                query_start_loc=metadata.query_start_loc[first : row + 1] - start,
                seq_lens=metadata.seq_lens[first:row],
                max_seq_len=max(lengths[first:row]),
                block_table=metadata.block_table[first:row],
                slot_mapping=metadata.slot_mapping[start:stop],
            )
            decodes.append(DecodeSpan(start, stop, sub))
            continue
        if stop > start:
            kv_len = lengths[row]
            n_pages = (kv_len + page_size - 1) // page_size
            pages = metadata.block_table[row, :n_pages]
            prefills.append(PrefillRow(start, stop, kv_len, pages))
        row += 1
    return prefills, decodes


class TuringBuilder(TritonAttentionMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        common = common_attn_metadata
        metadata = super().build(common_prefix_len, common, fast_build)
        if (
            metadata.max_query_len <= 1
            or common.causal is not True
            or self.vllm_config.speculative_config is not None
            or common.mm_req_doc_ranges is not None
            or metadata.rswa_window is not None
            or common.dcp_local_seq_lens is not None
        ):
            return metadata
        starts = common.query_start_loc_cpu[: common.num_reqs + 1].tolist()
        # V2 supplies exact host lengths outside async speculative decoding.
        lengths = common.seq_lens_cpu_upper_bound
        if lengths is None:
            lengths = common.seq_lens
        lengths = lengths[: common.num_reqs].tolist()
        if any(k < b - a for a, b, k in zip(starts, starts[1:], lengths)):
            # Synthetic graph/profile inputs can have placeholder KV lengths.
            return metadata
        metadata.turing_rows = _split_rows(metadata, starts, lengths, self.block_size)
        return metadata


def _prefill(query, key, value, output, scale):
    # Use each KV head as a batch item. The four Q heads in its group share
    # K and V through a zero head stride. All three tensors are [B,H,L,D].
    kv_heads = key.size(1)
    group = query.size(1) // kv_heads
    q = query.unflatten(1, (kv_heads, group)).permute(1, 2, 0, 3)
    k = key.transpose(0, 1).unsqueeze(1).expand(-1, group, -1, -1)
    v = value.transpose(0, 1).unsqueeze(1).expand_as(k)
    if query.size(0) == key.size(0):
        result = scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
    else:
        mask = causal_lower_right(query.size(0), key.size(0))
        result = scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    output.unflatten(1, (kv_heads, group)).permute(1, 2, 0, 3).copy_(result)


class TuringImpl(TritonAttentionImpl):
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        rows = getattr(attn_metadata, "turing_rows", None)
        if (
            rows is None
            or self.attn_type != AttentionType.DECODER
            or query.dtype != torch.float16
            or kv_cache.dtype != torch.float16
            or self.kv_cache_dtype not in ("auto", "float16")
            or self.sliding_window != (-1, -1)
            or self.logits_soft_cap
            or self.alibi_slopes is not None
            or self.sinks is not None
            or output_scale is not None
            or output_block_scale is not None
        ):
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        prefills, decodes = rows
        for span in decodes:
            sl = slice(span.start, span.stop)
            super().forward(
                layer,
                query[sl],
                key[sl] if key is not None else None,
                value[sl] if value is not None else None,
                kv_cache,
                span.metadata,
                output[sl],
            )

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            for row in prefills:
                sl = slice(row.start, row.stop)
                if (
                    row.kv_len == row.stop - row.start
                    and key is not None
                    and value is not None
                    and self.kv_sharing_target_layer_name is None
                ):
                    _prefill(query[sl], key[sl], value[sl], output[sl], self.scale)
                else:
                    # Cache is logically [page, head, slot, K|V]. Gather in
                    # token order for either physical KV cache layout.
                    pages = kv_cache.transpose(1, 2).index_select(0, row.pages)
                    packed = pages.flatten(0, 1)[: row.kv_len]
                    k, v = packed.split(self.head_size, dim=-1)
                    _prefill(query[sl], k, v, output[sl], self.scale)
        return output


class TuringBackend(TritonAttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["auto", "float16"]

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_builder_cls():
        return TuringBuilder

    @staticmethod
    def get_impl_cls():
        return TuringImpl

    @classmethod
    def supports_compute_capability(cls, capability):
        return capability.to_int() == 75

    @classmethod
    def supports_batch_invariance(cls):
        return False


def register():
    register_backend(AttentionBackendEnum.CUSTOM, f"{__name__}.TuringBackend")
