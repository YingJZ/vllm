from dataclasses import dataclass

@dataclass
class ArkValeConfig:
    page_budget: int = 4
    n_sink_pages: int = 1
    n_win_pages: int = 0
    cpu_blocks_ratio: float = 1.0     # CPU block 数量应该为 GPU block 数量的 n_cpu_blocks_ratio 倍
