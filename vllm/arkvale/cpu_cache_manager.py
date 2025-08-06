from collections import defaultdict
from vllm.logger import init_logger
from vllm.utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock

logger = init_logger(__name__)

class CPUCacheManager:
    def __init__(self, num_cpu_blocks: int, block_size: int, enable_caching = False, enable_kv_cache_events = False, **kwargs):
        self.num_cpu_blocks = num_cpu_blocks
        self.block_size = block_size
        self.enable_caching = enable_caching
        self.enable_kv_cache_events = enable_kv_cache_events

        logger.info(f"CPUCacheManager 初始化: num_cpu_blocks={num_cpu_blocks}, block_size={block_size}, "
                    f"enable_caching={enable_caching}, enable_kv_cache_events={enable_kv_cache_events}")

        self.block_pool = BlockPool(num_cpu_blocks, enable_caching, enable_kv_cache_events)
        self.req_to_blocks: defaultdict[str,
                                        list[KVCacheBlock]] = defaultdict(list)

    def allocate_new_blocks(self, request_id: str, num_tokens: int) -> list[KVCacheBlock]:
        """
        （如果有必要）这个函数为 request_id 分配新的 CPU KV 块，并返回这些新分配的块
        NOTE: 和 GPU 块不同，CPU 块的数量为 num_tokens // block_size 下取整
        """
        req_blocks = self.req_to_blocks[request_id]
        num_required_blocks = num_tokens // self.block_size     # NOTE: 这里和 GPU 块不同！
        num_new_blocks = num_required_blocks - len(req_blocks)
        if num_new_blocks <= 0:
            return []
        else:
            new_blocks = self.block_pool.get_new_blocks(num_new_blocks)
            req_blocks.extend(new_blocks)
            return new_blocks
    
    def free(self, request_id: str):
        """
        释放 request_id 的所有 CPU 块
        """
        if request_id not in self.req_to_blocks:
            return

        blocks = self.req_to_blocks[request_id]
        self.block_pool.free_blocks(blocks)
        del self.req_to_blocks[request_id]