# 基于 vLLM 0.9.2 V1 实现 ArkVale

这是一个基于 vLLM 0.9.2 V1 实现 ArkVale 的示例。由于该实现是实验性质的，所以有些实现非常粗糙，可能不够完善。

本次实现中新增的文件如下：

- vllm/arkvale/benchmark.py
- vllm/arkvale/config.py
- vllm/arkvale/cpu_cache_manager.py
- vllm/arkvale/digest.py

## 环境变量

调整 ArkVale 的相关配置是通过设置以下环境变量来实现的：

| 环境变量 | 取值 | 说明 |
| -------- | ---- | ---- |
|`ENABLE_ARKVALE`| `1`/`true`/other | 是否启用 ArkVale，**默认不启用** |
|`ARKVALE_PAGE_BUDGET`| int | 页面数量预算 (= token预算 / block size) |
|`ARKVALE_CPU_BLOCKS_RATIO`| float | CPU 块的数量是 GPU 块的多少倍 |

PyTorch Profiler 的相关配置可以通过设置以下环境变量来实现:

| 环境变量 | 取值 | 说明 |
| -------- | ---- | ---- |
|`VLLM_ENABLE_ARKVALE_PROFILING`| `true`/`false` | 是否启用 PyTorch Profiler，默认不启用 |
|`VLLM_ARKVALE_PROFILER_OUTPUT_DIR`| 路径 | PyTorch Profiler 的输出目录, 默认为 `/tmp/arkvale_profiler` |
|`VLLM_ARKVALE_PROFILER_MAX_STEPS`| int | 收集多少轮 forward 过程的性能数据，默认收集 10 轮 |

开启/关闭计算每个 token 耗时的 benchmark 功能可以通过修改环境变量 `ARKVALE_BENCHMARK` 实现。


## 示例代码与测试脚本

`arkvale_scripts` 目录下提供了我实验用到的几个脚本，供参考

- test.py: 一个简单的示例
- test_passkey.py: 用于运行 Passkey 相关的测试脚本
- test_gov_report.py: 用于测试每个 token 耗时的脚本