import os
from dataclasses import dataclass

@dataclass
class ArkValeConfig:
    page_budget: int = int(os.environ.get("ARKVALE_PAGE_BUDGET", 8))
    n_sink_pages: int = int(os.environ.get("ARKVALE_SINK_PAGES", 1))
    n_win_pages: int = 0
    cpu_blocks_ratio: float = float(os.environ.get("ARKVALE_CPU_BLOCKS_RATIO", 2.0))     # CPU block 数量应该为 GPU block 数量的 n_cpu_blocks_ratio 倍
