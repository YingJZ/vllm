#!/usr/bin/env python3
"""
ArkVale Profiling 示例 - 分析异步 KV cache swap 和模型前向的 overlap

使用方法:
1. 设置环境变量启用 profiling
2. 运行 vLLM 服务
3. 分析 profiler 输出

环境变量:
- VLLM_ENABLE_ARKVALE_PROFILING=1  # 启用 profiling
- VLLM_ARKVALE_PROFILER_OUTPUT_DIR=/path/to/output  # 输出目录 (可选)
"""

import os
import time
import json
import glob
from typing import List, Dict, Any

def setup_profiling_environment():
    """设置 profiling 环境变量"""
    os.environ["VLLM_ENABLE_ARKVALE_PROFILING"] = "1"
    os.environ["VLLM_ARKVALE_PROFILER_OUTPUT_DIR"] = "/tmp/arkvale_profiler"
    os.environ["VLLM_ARKVALE_PROFILER_MAX_STEPS"] = "10"  # 收集10轮数据
    os.environ["VLLM_ARKVALE_FORCE_SYNC_SWAP"] = "false"  # 允许跨轮异步复制
    print("✅ 已设置 ArkVale profiling 环境变量")
    print("   - 收集轮数: 10")
    print("   - 异步模式: 启用（swap 可跨轮完成）")

def analyze_chrome_trace(trace_file: str):
    """分析 Chrome trace 文件，提取 overlap 信息"""
    print(f"\n📊 分析 trace 文件: {trace_file}")
    
    with open(trace_file, 'r') as f:
        trace_data = json.load(f)
    
    events = trace_data.get('traceEvents', [])
    
    # 按类型分类事件
    swap_events = []
    digest_events = []
    model_forward_events = []
    
    for event in events:
        if event.get('ph') != 'X':  # 只处理 Complete events
            continue
            
        name = event.get('name', '')
        
        if any(keyword in name.lower() for keyword in ['swap_async', 'arkvale_swap_out_async']):
            swap_events.append(event)
        elif any(keyword in name.lower() for keyword in ['digest', 'arkvale_generate_digests']):
            digest_events.append(event)
        elif 'model_forward' in name.lower():
            model_forward_events.append(event)
    
    print(f"  - Swap 事件: {len(swap_events)}")
    print(f"  - Digest 事件: {len(digest_events)}")
    print(f"  - Model Forward 事件: {len(model_forward_events)}")
    
    # 计算时间重叠
    def calculate_overlap_percentage(e1: Dict[str, Any], e2: Dict[str, Any]) -> float:
        start1, dur1 = e1.get('ts', 0), e1.get('dur', 0)
        start2, dur2 = e2.get('ts', 0), e2.get('dur', 0)
        end1, end2 = start1 + dur1, start2 + dur2
        
        overlap_start = max(start1, start2)
        overlap_end = min(end1, end2)
        
        if overlap_end <= overlap_start:
            return 0.0
        
        overlap_duration = overlap_end - overlap_start
        total_duration = max(dur1, dur2)
        return (overlap_duration / total_duration) * 100 if total_duration > 0 else 0.0
    
    # 分析各种操作的重叠
    analyses = [
        ("🔄 Swap ↔ Digest", swap_events, digest_events),
        ("🔄 Swap ↔ Model Forward", swap_events, model_forward_events),  
        ("🔄 Digest ↔ Model Forward", digest_events, model_forward_events)
    ]
    
    for name, events1, events2 in analyses:
        overlaps = []
        for e1 in events1:
            for e2 in events2:
                overlap = calculate_overlap_percentage(e1, e2)
                if overlap > 0:
                    overlaps.append(overlap)
        
        if overlaps:
            avg_overlap = sum(overlaps) / len(overlaps)
            max_overlap = max(overlaps)
            print(f"  {name}:")
            print(f"    - 平均重叠率: {avg_overlap:.2f}%")
            print(f"    - 最大重叠率: {max_overlap:.2f}%")
            print(f"    - 重叠实例数: {len(overlaps)}")
        else:
            print(f"  {name}: 无重叠")

def analyze_profiler_output(output_dir: str = "/tmp/arkvale_profiler"):
    """分析 profiler 输出目录中的所有文件"""
    if not os.path.exists(output_dir):
        print(f"❌ Profiler 输出目录不存在: {output_dir}")
        return
    
    # 查找 trace 文件
    trace_files = glob.glob(f"{output_dir}/arkvale_overlap_trace_*.json")
    if not trace_files:
        print(f"❌ 未找到 trace 文件在 {output_dir}")
        return
    
    # 分析最新的 trace 文件
    latest_trace = max(trace_files, key=os.path.getctime)
    analyze_chrome_trace(latest_trace)
    
    # 显示表格文件路径
    table_files = glob.glob(f"{output_dir}/arkvale_overlap_table_*.txt")
    if table_files:
        latest_table = max(table_files, key=os.path.getctime)
        print(f"\n📋 详细性能表格: {latest_table}")
    
    print(f"\n🌐 要查看详细时间线，请:")
    print(f"   1. 打开 Chrome 浏览器")
    print(f"   2. 访问 chrome://tracing")
    print(f"   3. 加载文件: {latest_trace}")

def print_usage_guide():
    """打印使用指南"""
    print("""
🚀 ArkVale Profiling 使用指南

1️⃣ 启用 Profiling:
   export VLLM_ENABLE_ARKVALE_PROFILING=1
   export VLLM_ARKVALE_PROFILER_OUTPUT_DIR=/tmp/arkvale_profiler  # 可选

2️⃣ 运行 vLLM 服务:
   python -m vllm.entrypoints.openai.api_server \\
       --model /path/to/model \\
       --enable-arkvale \\
       --arkvale-cpu-blocks-ratio 2.0

3️⃣ 发送请求触发 ArkVale swap 操作:
   # 发送足够长的请求以触发 KV cache swap

4️⃣ 分析结果:
   python examples/arkvale_profiling_example.py --analyze

关键指标解读:
- 📈 重叠率越高，表示并行性越好
- 🎯 理想情况下，swap 操作应该与 model forward 完全重叠
- ⚡ digest 计算应该与 swap 复制部分重叠

Chrome Tracing 可视化:
- 🟢 绿色: GPU 内核执行
- 🔵 蓝色: CPU 函数调用  
- 🟡 黄色: 内存操作
- 时间轴可以缩放查看详细的执行顺序
""")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ArkVale Profiling 工具")
    parser.add_argument("--setup", action="store_true", help="设置 profiling 环境变量")
    parser.add_argument("--analyze", action="store_true", help="分析 profiler 输出")
    parser.add_argument("--output-dir", default="/tmp/arkvale_profiler", help="Profiler 输出目录")
    parser.add_argument("--guide", action="store_true", help="显示使用指南")
    parser.add_argument("--max-steps", type=int, default=10, help="Profiler 收集轮数")
    parser.add_argument("--force-sync", action="store_true", help="强制同步 swap 模式")
    
    args = parser.parse_args()
    
    if args.setup:
        setup_profiling_environment()
        if args.max_steps != 10:
            os.environ["VLLM_ARKVALE_PROFILER_MAX_STEPS"] = str(args.max_steps)
            print(f"   - 自定义收集轮数: {args.max_steps}")
        if args.force_sync:
            os.environ["VLLM_ARKVALE_FORCE_SYNC_SWAP"] = "true"
            print("   - 强制同步模式: 启用")
    elif args.analyze:
        analyze_profiler_output(args.output_dir)
    elif args.guide:
        print_usage_guide()
    else:
        print("使用 --help 查看可用选项")
        print("快速开始: python examples/arkvale_profiling_example.py --guide")
