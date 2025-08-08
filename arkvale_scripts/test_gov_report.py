import pandas as pd

data_path = r"/root/govreport-summarization/document/" + r"test-00000-of-00001.parquet"
df = pd.read_parquet(data_path)
candidate_prompts = df['report'].tolist()

prompts = []
for prompt in candidate_prompts:
    if abs(len(prompt) - 20000) < 1000:
    # if len(prompt) < 10000:
        prompts.append(prompt)

# prompts = prompts[:10]  # 取前 x 个 prompt

print(f"prompt 数量: {len(prompts)}")

#################################################################################

import os
os.environ["ARKVALE_PAGE_BUDGET"] = str(512 // 32)
os.environ["ENABLE_ARKVALE"] = "1"  # 启用 ArkVale 模式
os.environ["ARKVALE_BENCHMARK"] = "1"

from vllm import LLM, SamplingParams

sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=1024)

llm = LLM(
    model="/root/vllm/ckpts/llama-3.2-1B-Instruct", 
    gpu_memory_utilization=0.6, 
    max_model_len=64000,
    enforce_eager=True,  # 强制使用 eager 模式，便于单步调试
    enable_prefix_caching=False, # 禁用 prefix caching
    block_size=32, 
    max_num_seqs=4, # 最大并发序列数
)

outputs = llm.generate(prompts, sampling_params)
