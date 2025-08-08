# ArkVale性能基准测试模块

这个模块用于统计ArkVale推理过程中各个操作的耗时，帮助分析性能瓶颈。

## 功能特性

- **细粒度计时**: 分别统计估算、选择、召回、注意力计算和其他操作的时间
- **分层统计**: 支持按模型层分别统计性能
- **线程安全**: 使用线程本地存储，支持多线程环境
- **易于集成**: 提供上下文管理器和函数调用两种使用方式
- **异步安全**: 使用CUDA事件计时，不影响并行的异步操作（如swap out）
- **流感知**: 支持指定特定CUDA stream进行计时
- **精确计时**: 自动处理CUDA同步，确保计时准确性

## 主要组件

### 1. 数据结构

- `TokenStats`: 单个token的性能统计
- `BenchmarkStats`: 整体性能统计，包含所有token和分层数据

### 2. 核心功能

- `enable_benchmark()` / `disable_benchmark()`: 启用/禁用基准测试
- `start_token_benchmark()` / `finish_token_benchmark()`: 开始/结束token基准测试
- `time_estimate()`, `time_select()`, `time_recall()`, `time_attn()`: 各操作的计时上下文管理器

## 使用方法

### 基本使用

```python
from vllm.arkvale import benchmark

# 启用基准测试
benchmark.enable_benchmark()

# 开始统计一个token
benchmark.start_token_benchmark(layer_idx=0)

# 使用上下文管理器计时各个操作
with benchmark.time_estimate():
    # 估算页面重要性的代码
    calculate_importance_scores()

with benchmark.time_select():
    # 选择页面的代码
    select_pages_to_swap()

with benchmark.time_recall():
    # 召回页面的代码
    recall_pages_from_cpu()

with benchmark.time_attn():
    # 注意力计算的代码
    compute_attention()

# 结束token统计
benchmark.finish_token_benchmark()

# 打印统计摘要
benchmark.print_benchmark_summary()
```

### 手动计时

```python
from vllm.arkvale import benchmark

benchmark.enable_benchmark()
benchmark.start_token_benchmark()

# 手动计时
timer = benchmark.BenchmarkTimer()
timer.start()
# ... 执行操作 ...
elapsed_time = timer.stop()
benchmark.record_estimate_time(elapsed_time)

benchmark.finish_token_benchmark()
```

### 异步安全使用（推荐）

```python
from vllm.arkvale import benchmark

# 启用异步安全模式（默认启用）
benchmark.enable_benchmark()
benchmark.enable_async_safe_timing()  # 确保启用异步安全模式

# 在有异步swap操作的环境中安全计时
benchmark.start_token_benchmark(layer_idx=0)

with benchmark.time_estimate():
    # 估算操作，不会影响并行的异步swap
    calculate_importance_scores()

with benchmark.time_attn():
    # 注意力计算，与异步操作并行执行
    compute_attention()

benchmark.finish_token_benchmark()
```

### 流感知计时

```python
import torch
from vllm.arkvale import benchmark

# 创建特定的CUDA stream
compute_stream = torch.cuda.Stream()

benchmark.start_token_benchmark()

# 在特定stream上计时
with torch.cuda.stream(compute_stream):
    with benchmark.time_attn(target_stream=compute_stream):
        # 在指定stream上执行操作
        result = model_forward()

benchmark.finish_token_benchmark()
```

## 统计输出示例

```
=== ArkVale Performance Benchmark Summary ===
Total tokens processed: 100
Average Estimate time: 1.20 ms
Average Select time: 0.50 ms
Average Recall time: 2.30 ms
Average Attention time: 12.40 ms
Average Others time: 0.60 ms
Average Total time: 17.00 ms

=== Time Distribution ===
Estimate: 7.1%
Select: 2.9%
Recall: 13.5%
Attention: 72.9%
Others: 3.5%

=== Per-Layer Statistics ===
Layer 0: Total=16.80ms, Estimate=1.15ms, Select=0.48ms, Recall=2.20ms, Attn=12.20ms
Layer 1: Total=17.20ms, Estimate=1.25ms, Select=0.52ms, Recall=2.40ms, Attn=12.60ms
```

## 代码集成

该模块已经集成到 `vllm/attention/layer.py` 中的关键函数：

1. **`calculate_arkvale_scores()`**: 估算页面重要性时间
2. **`swap_arkvale_pages()`**: 页面选择时间
3. **`swap_in_page()`**: 页面召回时间
4. **`unified_attention_with_output()`**: 注意力计算时间和总体统计

## API参考

### 主要函数

- `enable_benchmark()`: 启用基准测试
- `disable_benchmark()`: 禁用基准测试
- `is_benchmark_enabled()`: 检查是否启用
- `enable_async_safe_timing()`: 启用异步安全计时模式（推荐）
- `disable_async_safe_timing()`: 禁用异步安全计时模式
- `is_async_safe_timing_enabled()`: 检查异步安全模式是否启用
- `reset_benchmark_stats()`: 重置统计数据
- `get_benchmark_stats()`: 获取统计对象
- `print_benchmark_summary()`: 打印摘要

### 计时函数

- `start_token_benchmark(layer_idx=None)`: 开始token计时
- `finish_token_benchmark()`: 结束token计时
- `record_estimate_time(elapsed_time)`: 记录估算时间
- `record_select_time(elapsed_time)`: 记录选择时间
- `record_recall_time(elapsed_time)`: 记录召回时间
- `record_attn_time(elapsed_time)`: 记录注意力时间

### 上下文管理器

- `time_estimate(target_stream=None)`: 估算时间计时上下文
- `time_select(target_stream=None)`: 选择时间计时上下文
- `time_recall(target_stream=None)`: 召回时间计时上下文
- `time_attn(target_stream=None)`: 注意力时间计时上下文

所有上下文管理器都支持可选的 `target_stream` 参数，用于指定特定的CUDA stream进行计时。

## 注意事项

1. **性能开销**: 基准测试会产生少量性能开销，生产环境中建议按需启用
2. **内存使用**: 统计数据会累积在内存中，长时间运行时注意调用 `reset_benchmark_stats()`
3. **线程安全**: 模块使用线程本地存储，支持多线程但每个线程的统计是独立的
4. **异步操作兼容性**: 
   - **推荐**: 使用异步安全模式（默认启用），不会影响并行的异步操作
   - **注意**: 禁用异步安全模式会调用 `torch.cuda.synchronize()`，可能阻塞异步操作
5. **CUDA stream管理**: 支持指定特定stream进行计时，适用于复杂的多stream场景

## 运行示例

### 基本示例
```bash
cd /home/yingjz/vllm
python vllm/arkvale/benchmark_example.py
```

### 异步安全示例
```bash
cd /home/yingjz/vllm
python vllm/arkvale/benchmark_async_safe_example.py
```

## 最佳实践

1. **生产环境**: 默认使用异步安全模式，避免影响异步操作
2. **开发调试**: 可以禁用异步安全模式获得更严格的同步计时
3. **多stream场景**: 使用 `target_stream` 参数指定特定stream
4. **长时间运行**: 定期调用 `reset_benchmark_stats()` 避免内存累积
5. **性能分析**: 结合分层统计分析不同层的性能特征 