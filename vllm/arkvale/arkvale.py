from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm.envs as envs

@dataclass
class KVCachePage:
    layer_index: int
    layer_name: str
    cpu_block_id: int
    gpu_block_id: Optional[int] = None
    is_full: bool = False
    num_tokens: int = 0
    last_accessed: float = 0.0
