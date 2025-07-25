from dataclasses import dataclass

@dataclass
class ArkValeConfig:
    page_budget: int = 4
    n_sink_pages: int = 1
    n_win_pages: int = 1
