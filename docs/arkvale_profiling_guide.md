# ArkVale Profiling 使用指南

这个工具帮助您分析 ArkVale 系统中异步 KV cache swap 与模型前向计算的重叠情况。

## 主要改进

### 1. 持久化 Profiler
- ✨ **一个文件覆盖多轮**: 不再每次 forward 都生成单独文件
- 📊 **自动收集**: 达到指定轮数后自动保存结果
- 🎯 **更好的分析**: 可以观察多轮的整体性能模式

### 2. 真正的异步 Swap
- 🚀 **跨轮完成**: Swap 操作不必在当前轮完成
- ⚡ **更高吞吐**: 减少同步等待，提升整体性能
- 🔄 **灵活配置**: 可选择强制同步或异步模式

## 快速开始

### 1. 设置环境变量

```bash
# 基本配置
export VLLM_ENABLE_ARKVALE_PROFILING=1
export VLLM_ARKVALE_PROFILER_OUTPUT_DIR=/tmp/arkvale_profiler
export VLLM_ARKVALE_PROFILER_MAX_STEPS=10  # 收集轮数

# 可选：控制 swap 行为
export VLLM_ARKVALE_FORCE_SYNC_SWAP=false  # true=强制同步, false=异步(默认)
```

或者使用脚本：
```bash
python examples/arkvale_profiling_example.py --setup --max-steps 15
```

### 2. 运行 vLLM 服务

```bash
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/model \
    --enable-arkvale \
    --arkvale-cpu-blocks-ratio 2.0
```

### 3. 发送请求

发送足够长的请求以触发 KV cache swap 操作。Profiler 会在后台自动收集数据。

### 4. 分析结果

```bash
python examples/arkvale_profiling_example.py --analyze
```

## 环境变量说明

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `VLLM_ENABLE_ARKVALE_PROFILING` | - | 启用 profiling（设为1） |
| `VLLM_ARKVALE_PROFILER_OUTPUT_DIR` | `/tmp/arkvale_profiler` | 输出目录 |
| `VLLM_ARKVALE_PROFILER_MAX_STEPS` | `10` | 收集多少轮数据后保存 |
| `VLLM_ARKVALE_FORCE_SYNC_SWAP` | `false` | 是否强制同步 swap |

## 输出文件

每次收集完成会生成两个文件：

1. **Chrome Trace 文件** (`arkvale_overlap_trace_<timestamp>.json`)
   - 在 Chrome 浏览器中打开 `chrome://tracing`
   - 加载此文件查看详细时间线
   - 可视化各操作的执行顺序和重叠情况

2. **性能表格** (`arkvale_overlap_table_<timestamp>.txt`)
   - CPU/CUDA 时间统计
   - 内存使用分析
   - 适合快速查看数值结果

## 关键指标解读

### 重叠率分析
- **Swap ↔ Digest**: swap 复制与 digest 计算的重叠
- **Swap ↔ Model Forward**: swap 与模型前向的重叠（最重要）
- **Digest ↔ Model Forward**: digest 计算与模型前向的重叠

### 理想目标
- 🎯 Swap 与 Model Forward 重叠率 > 80%
- ⚡ Digest 计算时间 < Swap 时间的 50%
- 🔄 异步模式下无明显同步等待

## Chrome Tracing 使用技巧

1. **时间轴缩放**: 使用鼠标滚轮放大查看细节
2. **事件筛选**: 搜索 "arkvale" 快速定位相关事件
3. **颜色含义**:
   - 🟢 绿色: GPU 内核执行
   - 🔵 蓝色: CPU 函数调用
   - 🟡 黄色: 内存操作
4. **重叠检查**: 查看不同 stream 上的并行执行

## 故障排除

### 问题：没有生成 profiler 文件
- 检查环境变量是否正确设置
- 确保输出目录有写权限
- 验证是否达到了 `MAX_STEPS` 轮数

### 问题：重叠率很低
- 尝试增加 `cpu_blocks_ratio` 提供更多 CPU 内存
- 检查是否有其他 GPU 任务干扰
- 考虑调整 CUDA stream 数量

### 问题：性能下降
- 如果 profiling 影响性能，减少 `MAX_STEPS`
- 在生产环境中关闭 profiling
- 使用异步模式避免不必要的同步

## 高级用法

### 自定义分析
```python
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

# 在代码中手动分析
runner = GPUModelRunner(...)
runner.analyze_overlap_summary("/custom/profiler/dir")
```

### 批量分析多个文件
```bash
for dir in /path/to/profiler/outputs/*; do
    python examples/arkvale_profiling_example.py --analyze --output-dir "$dir"
done
```
