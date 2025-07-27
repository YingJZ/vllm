# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer."""
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm.envs as envs
from vllm.attention import AttentionType
from vllm.attention.selector import backend_name_to_enum, get_attn_backend
from vllm.config import CacheConfig, get_current_vllm_config
from vllm.distributed.kv_transfer import (get_kv_transfer_group,
                                          has_kv_transfer_group,
                                          is_v1_kv_transfer_group)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig)
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.platforms import _Backend, current_platform
from vllm.utils import direct_register_custom_op
from vllm.v1.attention.backends.utils import validate_kv_sharing_target
from vllm.arkvale.config import ArkValeConfig
from vllm.logger import init_logger

logger = init_logger(__name__)

class Attention(nn.Module):
    """Attention layer.

    This class takes query, key, and value tensors as input. The input tensors
    can either contain prompt tokens or generation tokens.
    The class does the following:

    1. Store the input key and value tensors in the KV cache.
    2. Perform (multi-head/multi-query/grouped-query) attention.
    3. Return the output tensor.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: Optional[int] = None,
        alibi_slopes: Optional[List[float]] = None,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        blocksparse_params: Optional[Dict[str, Any]] = None,
        logits_soft_cap: Optional[float] = None,
        per_layer_sliding_window: Optional[int] = None,
        use_mla: bool = False,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: Optional[str] = None,
        **extra_impl_args,
    ) -> None:
        """
        The KV cache is stored inside this class and is accessed via
        `self.kv_cache`.
        """
        super().__init__()
        if per_layer_sliding_window is not None:
            # per-layer sliding window
            sliding_window = per_layer_sliding_window
        elif cache_config is not None:
            # model-level sliding window
            sliding_window = cache_config.sliding_window
        else:
            sliding_window = None

        if cache_config is not None:
            kv_cache_dtype = cache_config.cache_dtype
            block_size = cache_config.block_size
            is_attention_free = cache_config.is_attention_free
            calculate_kv_scales = cache_config.calculate_kv_scales
        else:
            kv_cache_dtype = "auto"
            block_size = 16
            is_attention_free = False
            calculate_kv_scales = False
        if num_kv_heads is None:
            num_kv_heads = num_heads
        assert num_heads % num_kv_heads == 0, \
            f"num_heads ({num_heads}) is not " \
            f"divisible by num_kv_heads ({num_kv_heads})"

        # The default k/v_scale is set to 1.0. This is ignored
        # when kv-cache is not fp8, and should be used with
        # kv-cache in fp8_e5m2. For kv-cache in fp8_e4m3, we
        # expect the pre-quantized k/v_scale to be loaded along
        # with the model weights.
        self.kv_cache_dtype = kv_cache_dtype
        self.calculate_kv_scales = calculate_kv_scales
        self._k_scale = torch.tensor(1.0, dtype=torch.float32)
        self._v_scale = torch.tensor(1.0, dtype=torch.float32)
        # FlashAttn doesn't support quantizing the kv-cache only
        # but requires q to be quantized as well.
        self._q_scale = torch.tensor(1.0, dtype=torch.float32)
        self._prob_scale = torch.tensor(1.0, dtype=torch.float32)

        # We also keep the float32 versions of k/v_scale for attention
        # backends that don't support tensors (Flashinfer)
        self._k_scale_float = 1.0
        self._v_scale_float = 1.0

        self.use_mla = use_mla
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.sliding_window = sliding_window

        quant_method = quant_config.get_quant_method(
            self, prefix=prefix) if quant_config else None
        if quant_method is not None and not isinstance(
                quant_method, UnquantizedLinearMethod):
            assert isinstance(quant_method, BaseKVCacheMethod)
            # TODO (mgoin): kv cache dtype should be specified in the FP8
            # checkpoint config and become the "auto" behavior
            if self.kv_cache_dtype == "fp8_e5m2":
                raise ValueError("fp8_e5m2 kv-cache is not supported with "
                                 "fp8 checkpoints.")
            # If quantization is enabled, we make "k_scale" and "v_scale"
            # parameters so that it can be loaded from the model checkpoint.
            # The k/v_scale will then be converted back to native float32
            # values after weight loading.
            self.quant_method = quant_method
            self.quant_method.create_weights(self)

        # During model initialization, the default dtype is set as the model
        # weight and activation dtype.
        dtype = torch.get_default_dtype()
        attn_backend = get_attn_backend(head_size,
                                        dtype,
                                        kv_cache_dtype,
                                        block_size,
                                        is_attention_free,
                                        blocksparse_params is not None,
                                        use_mla=use_mla)
        impl_cls = attn_backend.get_impl_cls()
        self.impl = impl_cls(num_heads, head_size, scale, num_kv_heads,
                             alibi_slopes, sliding_window, kv_cache_dtype,
                             blocksparse_params, logits_soft_cap, attn_type,
                             kv_sharing_target_layer_name, **extra_impl_args)
        self.backend = backend_name_to_enum(attn_backend.get_name())
        self.dtype = dtype

        # For cuda-alike (CUDA and ROCM) and cpu platforms, we control how
        # torch.compile works by registering the attention as one giant
        # opaque custom op. For other platforms, we directly call them
        # and let torch.compile handle them.
        self.use_direct_call = not current_platform.is_cuda_alike(
        ) and not current_platform.is_cpu()

        self.use_output = attn_backend.accept_output_buffer
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        self.layer_name = prefix
        self.attn_type = attn_type

        if kv_sharing_target_layer_name is not None:
            if not envs.VLLM_USE_V1:
                raise NotImplementedError(
                    "Cross-layer KV sharing is not supported in V0.")

            validate_kv_sharing_target(
                prefix,
                kv_sharing_target_layer_name,
                compilation_config.static_forward_context,
            )
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        # use a placeholder kv cache tensor during init, which will be replaced
        # by bind_kv_cache
        # this variable will not be accessed if use_direct_call is True
        self.kv_cache = [
            torch.tensor([]) for _ in range(get_current_vllm_config(
            ).parallel_config.pipeline_parallel_size)
        ]

        # [Arkvale] 这里的 kv_cache 只包含当前层的信息，layer_tables 和 digests 包含所有层的信息
        self.kv_cache_cpu = None # 和 kv_cache 的形状相同，为 tensor([2, 2140, 16, 8, 64])
        self.layer_tables = None # dict[str, tensor] req_id -> (num_layers, num_blocks) 
        self.digests = None  # req_id -> digest (num_layers, 2, self.digest_max_num_blocks, num_kv_heads, head_size)
        self.arkvale_config = ArkValeConfig()
        self.block_size = block_size
        self.layer_index = None # 当前层在所有层中的索引，用于从 digests 中获取当前层的 digest

        self.q_range = torch.tensor(envs.Q_SCALE_CONSTANT, dtype=torch.float32)
        self.k_range = torch.tensor(envs.K_SCALE_CONSTANT, dtype=torch.float32)
        self.v_range = torch.tensor(envs.V_SCALE_CONSTANT, dtype=torch.float32)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        # For some alternate attention backends like MLA the attention output
        # shape does not match the query shape, so we optionally let the model
        # definition specify the output tensor shape.
        output_shape: Optional[torch.Size] = None,
    ) -> torch.Tensor:
        """
        The KV cache is stored inside this class and is accessed via
        `self.kv_cache`.

        Attention metadata (`attn_metadata`) is set using a context manager in
        the model runner's `execute_model` method. It is accessed via forward
        context using
        `vllm.forward_context.get_forward_context().attn_metadata`.
        """
        if self.calculate_kv_scales:
            attn_metadata = get_forward_context().attn_metadata
            if attn_metadata.enable_kv_scales_calculation:
                self.calc_kv_scales(query, key, value)
        if self.use_output:
            output_shape = (output_shape
                            if output_shape is not None else query.shape)
            output = torch.zeros(output_shape,
                                 dtype=query.dtype,
                                 device=query.device)
            hidden_size = output_shape[-1]
            # We skip reshaping query, key and value tensors for the MLA
            # backend since these tensors have different semantics and are
            # processed differently.
            if not self.use_mla:
                # Reshape the query, key, and value tensors.
                # NOTE(woosuk): We do this outside the custom op to minimize the
                # CPU overheads from the non-CUDA-graph regions.
                query = query.view(-1, self.num_heads, self.head_size)
                output = output.view(-1, self.num_heads, self.head_size)
                if key is not None:
                    key = key.view(-1, self.num_kv_heads, self.head_size)
                if value is not None:
                    value = value.view(-1, self.num_kv_heads, self.head_size)
            if self.use_direct_call:
                forward_context: ForwardContext = get_forward_context()
                attn_metadata = forward_context.attn_metadata
                if isinstance(attn_metadata, dict):
                    attn_metadata = attn_metadata[self.layer_name]
                self_kv_cache = self.kv_cache[forward_context.virtual_engine]
                self.impl.forward(self,
                                  query,
                                  key,
                                  value,
                                  self_kv_cache,
                                  attn_metadata,
                                  output=output)
            else:
                torch.ops.vllm.unified_attention_with_output(
                    query, key, value, output, self.layer_name)
            return output.view(-1, hidden_size)
        else:
            if self.use_direct_call:
                forward_context = get_forward_context()
                attn_metadata = forward_context.attn_metadata
                if isinstance(attn_metadata, dict):
                    attn_metadata = attn_metadata[self.layer_name]
                self_kv_cache = self.kv_cache[forward_context.virtual_engine]
                return self.impl.forward(self, query, key, value,
                                         self_kv_cache, attn_metadata)
            else:
                return torch.ops.vllm.unified_attention(
                    query, key, value, self.layer_name)

    def calc_kv_scales(self, query, key, value):
        self._q_scale.copy_(torch.abs(query).max() / self.q_range)
        self._k_scale.copy_(torch.abs(key).max() / self.k_range)
        self._v_scale.copy_(torch.abs(value).max() / self.v_range)
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()
        # We only calculate the scales once
        self.calculate_kv_scales = False

    def extra_repr(self) -> str:
        s = f"head_size={self.impl.head_size}"  # type: ignore
        s += f", num_heads={self.impl.num_heads}"  # type: ignore
        s += f", num_kv_heads={self.impl.num_kv_heads}"  # type: ignore
        s += f", scale={self.impl.scale}"  # type: ignore
        s += f", backend={self.impl.__class__.__name__}"
        return s

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        if hasattr(self.impl, "process_weights_after_loading"):
            self.impl.process_weights_after_loading(act_dtype)


class MultiHeadAttention(nn.Module):
    """Multi-headed attention without any cache, used for ViT."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: Optional[int] = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads

        assert self.num_heads % self.num_kv_heads == 0, \
            f"num_heads ({self.num_heads}) is not " \
            f"divisible by num_kv_heads ({self.num_kv_heads})"
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        dtype = torch.get_default_dtype()
        attn_backend = get_attn_backend(head_size,
                                        dtype,
                                        kv_cache_dtype=None,
                                        block_size=16,
                                        is_attention_free=False)
        backend = backend_name_to_enum(attn_backend.get_name())
        if current_platform.is_rocm():
            # currently, only torch_sdpa is supported on rocm
            self.attn_backend = _Backend.TORCH_SDPA
        else:
            if backend in {_Backend.FLASH_ATTN, _Backend.FLASH_ATTN_VLLM_V1}:
                backend = _Backend.XFORMERS

            self.attn_backend = backend if backend in {
                _Backend.TORCH_SDPA, _Backend.XFORMERS, _Backend.PALLAS_VLLM_V1
            } else _Backend.TORCH_SDPA

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """Input shape: batch_size x seq_len x hidden_size"""
        # TODO(Isotr0py): Use existing backend implementations and support FA3
        bsz, q_len, _ = query.size()
        kv_len = key.size(1)

        query = query.view(bsz, q_len, self.num_heads, self.head_size)
        key = key.view(bsz, kv_len, self.num_kv_heads, self.head_size)
        value = value.view(bsz, kv_len, self.num_kv_heads, self.head_size)

        if (num_repeat := self.num_queries_per_kv) > 1:
            # Handle MQA and GQA
            key = torch.repeat_interleave(key, num_repeat, dim=2)
            value = torch.repeat_interleave(value, num_repeat, dim=2)

        if self.attn_backend == _Backend.XFORMERS:
            from xformers import ops as xops

            out = xops.memory_efficient_attention_forward(query,
                                                          key,
                                                          value,
                                                          scale=self.scale)
        elif self.attn_backend == _Backend.TORCH_SDPA:
            query, key, value = (x.transpose(1, 2)
                                 for x in (query, key, value))
            out = F.scaled_dot_product_attention(query,
                                                 key,
                                                 value,
                                                 scale=self.scale)
            out = out.transpose(1, 2)
        elif self.attn_backend == _Backend.PALLAS_VLLM_V1:
            query, key, value = (x.transpose(1, 2)
                                 for x in (query, key, value))
            from torch_xla.experimental.custom_kernel import flash_attention
            out = flash_attention(query, key, value, sm_scale=self.scale)
            out = out.transpose(1, 2)

        return out.reshape(bsz, q_len, -1)


def wait_for_kv_layer_from_connector(layer_name: str):
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    connector = get_kv_transfer_group()

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None:
        return
    assert isinstance(attn_metadata, dict)
    connector.wait_for_layer_load(layer_name)


def maybe_save_kv_layer_to_connector(
    layer_name: str,
    kv_cache_layer: List[torch.Tensor],
):
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    connector = get_kv_transfer_group()

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None:
        return
    assert isinstance(attn_metadata, dict)
    connector.save_kv_layer(layer_name, kv_cache_layer,
                            attn_metadata[layer_name])


def unified_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    wait_for_kv_layer_from_connector(layer_name)

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if isinstance(attn_metadata, dict):
        attn_metadata = attn_metadata[layer_name]
    self = forward_context.no_compile_layers[layer_name]
    kv_cache = self.kv_cache[forward_context.virtual_engine]
    output = self.impl.forward(self, query, key, value, kv_cache,
                               attn_metadata)

    maybe_save_kv_layer_to_connector(layer_name, kv_cache)
    return output


def unified_attention_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty_like(query).contiguous()


direct_register_custom_op(
    op_name="unified_attention",
    op_func=unified_attention,
    mutates_args=[],
    fake_impl=unified_attention_fake,
    dispatch_key=current_platform.dispatch_key,
)


def calculate_arkvale_scores(query: torch.Tensor, digest: torch.Tensor) -> torch.Tensor:
    """计算每个 digest 的分数，会对所有 query 和所有 head 取平均
    Args:
        query: [num_queries, num_kv_heads, head_size]
        digest: [2, num_blocks, num_kv_heads, head_size]
    """
    b_max = digest[0]   # [num_blocks, num_kv_heads, head_size]
    b_min = digest[1]

    q = query.unsqueeze(1)   # [num_queries, 1, num_kv_heads, head_size]
    b_max = b_max.unsqueeze(0)   # [1, num_blocks, num_kv_heads, head_size]
    b_min = b_min.unsqueeze(0)

    prod_max = q * b_max   # [num_queries, num_blocks, num_kv_heads, head_size]
    prod_min = q * b_min

    head_scores = torch.max(prod_max, prod_min).sum(dim=-1)  # [num_queries, num_blocks, num_kv_heads]

    final_scores = head_scores.mean(dim=-1)  # [num_queries, num_blocks]
    return final_scores


def calculate_middle_indices(seq_len: int, block_size: int, config: ArkValeConfig) -> (int, int):
    # TODO: 根据 seq_len 计算 self.digest 中哪些块不是 sink pages 或 win pages
    # 返回 [start_idx, end_idx)，表示需要选 topk 的块的范围
    start_idx = config.n_sink_pages
    end_idx = config.n_sink_pages + (config.page_budget - config.n_sink_pages - config.n_win_pages - 1) 
    return start_idx, end_idx

def swap_in_page(cls: Attention, cpu_block_id: int, gpu_block_id: int) -> None:
    assert cls.kv_cache_cpu is not None, "CPU KV cache is not initialized"
    cls.kv_cache[0][:, gpu_block_id].copy_(cls.kv_cache_cpu[0][:, cpu_block_id], non_blocking=True)

def swap_arkvale_pages(cls: Attention, attn_metadata: Any, arkvale_scores: list[torch.Tensor], topk: int) -> None:
    """swap in/out arkvale pages according to importance scores
    NOTE: 如果需要访问 attn_metadata 中非 arkvale 开头的部分，需要注意与其他修改(如对 builder 的修改)的兼容性！
    """
    req_ids = attn_metadata.arkvale_req_ids
    req_lens = attn_metadata.arkvale_req_lens
    req_block_ids = attn_metadata.arkvale_req_block_ids
    req_cpu_block_ids = attn_metadata.arkvale_req_cpu_block_ids
    assert len(req_ids) == len(arkvale_scores)

    for req_id, req_len, arkvale_score, req_block_id in zip(req_ids, req_lens, arkvale_scores, req_block_ids):
        layer_table = cls.layer_tables[req_id]
        req_cpu_block_id = req_cpu_block_ids[req_id]
        assert layer_table is not None, f"Layer table for request {req_id} is None"
        assert cls.kv_cache_cpu is not None, "CPU KV cache is not initialized"

        start_idx, end_idx = calculate_middle_indices(req_len, cls.block_size, cls.arkvale_config)
        assert start_idx < end_idx, f"Invalid indices: start_idx={start_idx}, end_idx={end_idx}"

        middle_scores = arkvale_score[start_idx:end_idx]
        k = min(topk, end_idx - start_idx)
        _, top_indices_relative = torch.topk(middle_scores, k, largest=True)
        top_indices = top_indices_relative + start_idx

        swap_in_page_indices = top_indices.cpu().numpy().tolist()
        swap_out_indices = []

        for i in range(start_idx, end_idx):
            if layer_table[cls.layer_index][i] not in swap_in_page_indices:
                swap_out_indices.append(i)
            else: 
                swap_in_page_indices.remove(layer_table[cls.layer_index][i])

        assert len(swap_in_page_indices) <= len(swap_out_indices), f"{len(swap_in_page_indices)} pages to swap in, {len(swap_out_indices)} pages to swap out"
        for ind, swap_in_page_ind in zip(swap_out_indices, swap_in_page_indices):
            # 将 swap_in_page 的内容写入到 GPU KV cache 中
            # NOTE: 之前所有 block 相关的下标均为每个序列单独的 0, 1, 2 ...。这里需要根据每个序列的块表 block_ids 来将下标转化为全局 block id
            swap_in_page(cls, cpu_block_id=req_cpu_block_id[swap_in_page_ind], gpu_block_id=req_block_id[ind])
            # 更新 layer_table
            layer_table[ind] = swap_in_page_ind


def unified_attention_with_output(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    output_scale: Optional[torch.Tensor] = None,
) -> None:
    wait_for_kv_layer_from_connector(layer_name)
    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if isinstance(attn_metadata, dict):
        attn_metadata = attn_metadata[layer_name]
    self = forward_context.no_compile_layers[layer_name]
    kv_cache = self.kv_cache[forward_context.virtual_engine]

    # [Arkvale] 核心逻辑
    # 假设 attn_metadata 的类型为 FlashAttentionMetadata
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
    if isinstance(attn_metadata, FlashAttentionMetadata) and \
            attn_metadata.arkvale_decode_tokens is not None:
        assert isinstance(self, Attention)
        assert self.kv_cache_cpu is not None and self.layer_tables is not None and self.digests is not None
        arkvale_query = query[attn_metadata.arkvale_decode_tokens]  # 获取处于 arkvale decode 阶段的 query [num_queries, num_q_heads, head_size]
        assert len(arkvale_query) == len(attn_metadata.arkvale_req_ids)
        
        logger.debug(f"ArkVale decode tokens: {attn_metadata.arkvale_decode_tokens}")
        logger.debug(f"ArkVale req ids: {attn_metadata.arkvale_req_ids}")
        logger.debug(f"ArkVale req lens: {attn_metadata.arkvale_req_lens}")
        logger.debug(f"ArkVale req block ids: {attn_metadata.arkvale_req_block_ids}")
        logger.debug(f"ArkVale req cpu block ids: {attn_metadata.arkvale_req_cpu_block_ids}")

        # 计算重要性得分
        # NOTE: 每个 query 属于不同的 req_id, digest 也不同
        
        # 为每个 query 计算重要性得分
        arkvale_scores: list[torch.Tensor] = []
        for i, req_id in enumerate(attn_metadata.arkvale_req_ids):
            query_i = arkvale_query[i:i+1]  # [1, num_q_heads, head_size]
            digest_i = self.digests[req_id][self.layer_index]  # [2, digest_max_num_blocks, num_kv_heads, head_size]
            
            # digest_i[0] 存储 key 的最小值, digest_i[1] 存储 key 的最大值
            key_digest_min = digest_i[0]  # [digest_max_num_blocks, num_kv_heads, head_size]
            key_digest_max = digest_i[1]  # [digest_max_num_blocks, num_kv_heads, head_size]
            
            # 处理 MQA 情况：q heads 数量与 kv heads 数量不同
            # 需要将 query 重复以匹配 kv heads 的数量
            num_q_heads = query_i.shape[1]
            num_kv_heads = key_digest_min.shape[1]
            
            if num_q_heads != num_kv_heads:
                # MQA 情况：将 query 重复以匹配 kv heads
                repeat_factor = num_q_heads // num_kv_heads
                query_expanded = query_i.view(1, num_kv_heads, repeat_factor, -1).mean(dim=2)  # [1, num_kv_heads, head_size]
            else:
                query_expanded = query_i  # [1, num_q_heads, head_size]
            
            # 计算重要性得分：使用点乘
            # query_expanded: [1, num_kv_heads, head_size]
            # key_digest_min/max: [digest_max_num_blocks, num_kv_heads, head_size]
            
            # 确保数据类型一致性，避免 einsum 操作中的类型不匹配
            target_dtype = key_digest_min.dtype
            if query_expanded.dtype != target_dtype:
                query_expanded = query_expanded.to(target_dtype)
            
            # 计算与最小值和最大值的点乘得分
            scores_min = torch.einsum('qhd,bhd->qb', query_expanded, key_digest_min)  # [1, digest_max_num_blocks]
            scores_max = torch.einsum('qhd,bhd->qb', query_expanded, key_digest_max)  # [1, digest_max_num_blocks]

            scores = torch.max(scores_min, scores_max)  # [1, digest_max_num_blocks]
            
            arkvale_scores.append(scores.squeeze(0))
            
        # arkvale_scores = calculate_arkvale_scores(arkvale_query, self.digests)  # 计算每个 query 在各个块上的重要性得分 [num_queries, num_blocks] TODO: NOTE: win pages 中的最后一块可能不在 digest 中
        
        # topk_scores, topk_indices = torch.topk(arkvale_scores, topk, dim=1, sorted=False)  # 取重要性得分最大的 k 块  TODO: NOTE: 需要忽略 sink pages 和 win pages
        # topk_indices = topk_indices.cpu()   # [num_queries, topk]
        swap_arkvale_pages(self, attn_metadata, arkvale_scores, self.arkvale_config.topk)

        # TODO: 篡改 AttentionMetadata
        # NOTE: 最终没有在这里修改 OR 改写 FlashAttentionMetadataBuilder，但是注意是上面的 Arkvale 部分可能会用到 metadata（目前不会）

    self.impl.forward(self,
                      query,
                      key,
                      value,
                      kv_cache,
                      attn_metadata,
                      output=output,
                      output_scale=output_scale)

    maybe_save_kv_layer_to_connector(layer_name, kv_cache)


def unified_attention_with_output_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    output_scale: Optional[torch.Tensor] = None,
) -> None:
    return


direct_register_custom_op(
    op_name="unified_attention_with_output",
    op_func=unified_attention_with_output,
    mutates_args=["output"],
    fake_impl=unified_attention_with_output_fake,
    dispatch_key=current_platform.dispatch_key,
)
