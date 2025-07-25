import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def calc_digest_block(key_cache_block: torch.Tensor, digest_block: torch.Tensor) -> None:
    """
    [ArkVale] 计算每个块的 digest
    key_cache_block: Tensor([block_size, num_kv_heads, head_size])
    digest_block: Tensor([2, num_kv_heads, head_size])
    """
    assert digest_block.shape[0] == 2 and \
            key_cache_block.shape[1] == digest_block.shape[1] and \
            key_cache_block.shape[2] == digest_block.shape[2]

    digest_block[0] = torch.min(key_cache_block, dim=0).values
    digest_block[1] = torch.max(key_cache_block, dim=0).values
    center = (digest_block[0] + digest_block[1]) / 2
    dist = key_cache_block - center.unsqueeze(0) # 广播机制
    mean = dist.mean(dim=0)
    digest_block[0] = center - mean
    digest_block[1] = center + mean


def calc_digest(kv_caches: list[torch.Tensor], block_ids: list[int], seq_len: int, digest: torch.Tensor) -> None:
    """
    [ArkVale] 计算 digest (暂时只实现了论文中 acc 最高的 mean-长方体方式)    
    NOTE: 只计算完整的块对的 digest    
    kv_caches: list[ Tensor([2, num_blocks, block_size, num_kv_heads, head_size]) ]    
    block_ids: list[int]    
    seq_len: int    
    digest: Tensor([num_layers, 2, num_blocks, num_kv_heads, head_size])    
    """
    assert kv_caches[0].device == digest.device, "kv_caches and digest must be on the same device."

    block_size = kv_caches[0].shape[2]
    seq_num_blocks = (seq_len - 1) // block_size + 1
    assert seq_num_blocks == len(block_ids), f"seq_len != len(block_ids), {seq_num_blocks} != {len(block_ids)}"
    assert seq_num_blocks <= digest.shape[2], "seq_num_blocks > digest.shape[1] (digest_max_num_blocks)"
    
    for layer_idx, kv_cache in enumerate(kv_caches):
        for idx, block_id in enumerate(block_ids):
            if idx < seq_num_blocks - 1 or seq_len % block_size == 0:  # NOTE: 只计算完整的块对
                key_cache_block = kv_cache[0, block_id, :, :, :]
                calc_digest_block(key_cache_block, digest[layer_idx, :, idx, :, :])



        

