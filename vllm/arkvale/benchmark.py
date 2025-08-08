import os
import time
import threading
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import torch

@dataclass
class TokenStats:
    """单个token的性能统计"""
    estimate_time: float = 0.0  # 估算页面重要性的时间
    select_time: float = 0.0    # 选择页面的时间
    recall_time: float = 0.0    # 召回页面的时间
    attn_time: float = 0.0      # 注意力计算时间
    others_time: float = 0.0    # 其他操作时间
    total_time: float = 0.0     # 总时间

@dataclass 
class BenchmarkStats:
    """整体性能统计"""
    token_stats: List[TokenStats] = field(default_factory=list)
    layer_stats: Dict[int, List[TokenStats]] = field(default_factory=lambda: defaultdict(list))
    
    def add_token_stats(self, stats: TokenStats, layer_idx: Optional[int] = None):
        """添加token统计信息"""
        self.token_stats.append(stats)
        if layer_idx is not None:
            self.layer_stats[layer_idx].append(stats)
    
    def get_average_stats(self, layer_idx: Optional[int] = None) -> TokenStats:
        """获取平均统计信息"""
        if layer_idx is not None:
            stats_list = self.layer_stats[layer_idx]
        else:
            stats_list = self.token_stats
            
        if not stats_list:
            return TokenStats()
            
        n = len(stats_list)
        return TokenStats(
            estimate_time=sum(s.estimate_time for s in stats_list) / n,
            select_time=sum(s.select_time for s in stats_list) / n,
            recall_time=sum(s.recall_time for s in stats_list) / n,
            attn_time=sum(s.attn_time for s in stats_list) / n,
            others_time=sum(s.others_time for s in stats_list) / n,
            total_time=sum(s.total_time for s in stats_list) / n,
        )
    
    def print_summary(self, output_file: Optional[str] = None):
        """打印性能统计摘要"""
        if not self.token_stats:
            print("No benchmark data available")
            return
            
        avg_stats = self.get_average_stats()
        
        # Create output content
        output = []
        output.append("\n=== ArkVale Performance Benchmark Summary ===")
        output.append(f"Total tokens processed: {len(self.token_stats)}")
        output.append(f"Average Estimate time: {avg_stats.estimate_time*1000:.2f} ms")
        output.append(f"Average Select time: {avg_stats.select_time*1000:.2f} ms")
        output.append(f"Average Recall time: {avg_stats.recall_time*1000:.2f} ms")
        output.append(f"Average Attention time: {avg_stats.attn_time*1000:.2f} ms")
        output.append(f"Average Others time: {avg_stats.others_time*1000:.2f} ms")
        output.append(f"Average Total time: {avg_stats.total_time*1000:.2f} ms")
        
        # 打印各操作时间占比
        total = avg_stats.total_time
        if total > 0:
            output.append("\n=== Time Distribution ===")
            output.append(f"Estimate: {avg_stats.estimate_time/total*100:.1f}%")
            output.append(f"Select: {avg_stats.select_time/total*100:.1f}%") 
            output.append(f"Recall: {avg_stats.recall_time/total*100:.1f}%")
            output.append(f"Attention: {avg_stats.attn_time/total*100:.1f}%")
            output.append(f"Others: {avg_stats.others_time/total*100:.1f}%")
        
        # 分层统计
        if self.layer_stats:
            output.append("\n=== Per-Layer Statistics ===")
            for layer_idx in sorted(self.layer_stats.keys()):
                layer_avg = self.get_average_stats(layer_idx)
                output.append(f"Layer {layer_idx}: Total={layer_avg.total_time*1000:.2f}ms, "
                    f"Estimate={layer_avg.estimate_time*1000:.2f}ms, "
                    f"Select={layer_avg.select_time*1000:.2f}ms, "
                    f"Recall={layer_avg.recall_time*1000:.2f}ms, "
                    f"Attn={layer_avg.attn_time*1000:.2f}ms")
        
        # Print to console
        for line in output:
            print(line)

        # Write to file if specified
        if output_file:
            with open(output_file, 'w') as f:
                for line in output:
                    f.write(line + '\n')


class BenchmarkTimer:
    """计时器类 - 使用CUDA事件避免全局同步"""
    def __init__(self):
        self.start_event = None
        self.end_event = None
        self.elapsed_time = 0.0
        self.use_cuda_events = torch.cuda.is_available()
    
    def start(self):
        """开始计时"""
        if self.use_cuda_events:
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.start_event.record()
        else:
            self.start_time = time.perf_counter()
    
    def stop(self) -> float:
        """停止计时并返回耗时"""
        if self.use_cuda_events:
            if self.start_event is None:
                return 0.0
            self.end_event = torch.cuda.Event(enable_timing=True)
            self.end_event.record()
            # 等待结束事件完成
            self.end_event.synchronize()
            self.elapsed_time = self.start_event.elapsed_time(self.end_event) / 1000.0  # 转换为秒
        else:
            if not hasattr(self, 'start_time') or self.start_time is None:
                return 0.0
            self.elapsed_time = time.perf_counter() - self.start_time
        
        return self.elapsed_time
    
    def get_elapsed(self) -> float:
        """获取已耗时间"""
        return self.elapsed_time


class AsyncSafeBenchmarkTimer:
    """异步安全的计时器 - 不使用全局同步"""
    def __init__(self, target_stream=None):
        self.target_stream = target_stream
        self.start_event = None
        self.end_event = None
        self.elapsed_time = 0.0
        self.use_cuda_events = torch.cuda.is_available()
    
    def start(self):
        """开始计时"""
        if self.use_cuda_events:
            self.start_event = torch.cuda.Event(enable_timing=True)
            if self.target_stream:
                self.start_event.record(self.target_stream)
            else:
                self.start_event.record()
        else:
            self.start_time = time.perf_counter()
    
    def stop(self) -> float:
        """停止计时并返回耗时"""
        if self.use_cuda_events:
            if self.start_event is None:
                return 0.0
            self.end_event = torch.cuda.Event(enable_timing=True)
            if self.target_stream:
                self.end_event.record(self.target_stream)
            else:
                self.end_event.record()
            
            # 只同步结束事件，不影响其他streams
            self.end_event.synchronize()
            self.elapsed_time = self.start_event.elapsed_time(self.end_event) / 1000.0
        else:
            if not hasattr(self, 'start_time') or self.start_time is None:
                return 0.0
            self.elapsed_time = time.perf_counter() - self.start_time
        
        return self.elapsed_time
    
    def get_elapsed(self) -> float:
        """获取已耗时间"""
        return self.elapsed_time


# 全局基准测试实例
_global_benchmark = BenchmarkStats()
_benchmark_enabled = os.environ.get("ARKVALE_BENCHMARK", "false").lower() in ("true", "1", "yes")
_use_async_safe_timing = True  # 默认使用异步安全计时
_thread_local = threading.local()

def enable_benchmark():
    """启用基准测试"""
    global _benchmark_enabled
    _benchmark_enabled = True

def disable_benchmark():
    """禁用基准测试"""
    global _benchmark_enabled
    _benchmark_enabled = False

def is_benchmark_enabled() -> bool:
    """检查基准测试是否启用"""
    return _benchmark_enabled

def enable_async_safe_timing():
    """启用异步安全计时模式（推荐）"""
    global _use_async_safe_timing
    _use_async_safe_timing = True

def disable_async_safe_timing():
    """禁用异步安全计时模式（可能影响异步操作）"""
    global _use_async_safe_timing
    _use_async_safe_timing = False

def is_async_safe_timing_enabled() -> bool:
    """检查是否启用了异步安全计时"""
    return _use_async_safe_timing

def get_current_token_stats() -> Optional[TokenStats]:
    """获取当前线程的token统计信息"""
    return getattr(_thread_local, 'current_stats', None)

def start_token_benchmark(layer_idx: Optional[int] = None):
    """开始token基准测试"""
    if not _benchmark_enabled:
        return
    _thread_local.current_stats = TokenStats()
    _thread_local.layer_idx = layer_idx
    _thread_local.token_start_time = time.perf_counter()

def finish_token_benchmark():
    """结束token基准测试"""
    if not _benchmark_enabled:
        return
    
    stats = getattr(_thread_local, 'current_stats', None)
    if stats is None:
        return
        
    # 计算总时间
    token_start_time = getattr(_thread_local, 'token_start_time', None)
    if token_start_time is not None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        stats.total_time = time.perf_counter() - token_start_time
        stats.others_time = max(0, stats.total_time - stats.estimate_time - stats.select_time - stats.recall_time - stats.attn_time)
    
    # 添加到全局统计
    layer_idx = getattr(_thread_local, 'layer_idx', None)
    _global_benchmark.add_token_stats(stats, layer_idx)
    
    # 清理线程本地数据
    _thread_local.current_stats = None
    _thread_local.layer_idx = None
    _thread_local.token_start_time = None

    # 如果采样的 token 超过一定数量，可以考虑将统计信息写入文件
    # if len(_global_benchmark.token_stats) % 1000 == 0:
    #     _global_benchmark.print_summary(output_file="benchmark_log.txt")

def record_estimate_time(elapsed_time: float):
    """记录估算时间"""
    if not _benchmark_enabled:
        return
    stats = get_current_token_stats()
    if stats:
        stats.estimate_time += elapsed_time

def record_select_time(elapsed_time: float):
    """记录选择时间"""
    if not _benchmark_enabled:
        return
    stats = get_current_token_stats()
    if stats:
        stats.select_time += elapsed_time

def record_recall_time(elapsed_time: float):
    """记录召回时间"""
    if not _benchmark_enabled:
        return
    stats = get_current_token_stats()
    if stats:
        stats.recall_time += elapsed_time

def record_attn_time(elapsed_time: float):
    """记录注意力计算时间"""
    if not _benchmark_enabled:
        return
    stats = get_current_token_stats()
    if stats:
        stats.attn_time += elapsed_time

def get_benchmark_stats() -> BenchmarkStats:
    """获取基准测试统计信息"""
    return _global_benchmark

def reset_benchmark_stats():
    """重置基准测试统计信息"""
    global _global_benchmark
    _global_benchmark = BenchmarkStats()

def print_benchmark_summary(output_file: Optional[str] = None):
    """打印基准测试摘要"""
    _global_benchmark.print_summary(output_file)

# 上下文管理器，用于方便的计时
class TimingContext:
    """计时上下文管理器"""
    def __init__(self, record_func, target_stream=None):
        self.record_func = record_func
        self.target_stream = target_stream
        
        # 根据配置选择计时器类型
        if _use_async_safe_timing:
            self.timer = AsyncSafeBenchmarkTimer(target_stream)
        else:
            self.timer = BenchmarkTimer()
    
    def __enter__(self):
        self.timer.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = self.timer.stop()
        self.record_func(elapsed)

def time_estimate(target_stream=None):
    """估算时间计时上下文"""
    return TimingContext(record_estimate_time, target_stream)

def time_select(target_stream=None):
    """选择时间计时上下文"""
    return TimingContext(record_select_time, target_stream)

def time_recall(target_stream=None):
    """召回时间计时上下文"""
    return TimingContext(record_recall_time, target_stream)

def time_attn(target_stream=None):
    """注意力计算时间计时上下文"""
    return TimingContext(record_attn_time, target_stream)
