import os
import time

from vllm import LLM, SamplingParams

# os.environ["VLLM_TORCH_PROFILER_DIR"] = "./vllm_profiler"
os.environ["ENABLE_ARKVALE"] = "1"

if __name__ == '__main__':
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=128)

    llm = LLM(
        model="ckpts/llama-3.2-1B-Instruct", 
        gpu_memory_utilization=0.6, 
        max_model_len=32768,
        enforce_eager=True,  # 强制使用 eager 模式，便于单步调试
        enable_prefix_caching=False, # 禁用 prefix caching
        block_size=16, 
    )

    outputs = llm.generate(prompts, sampling_params)

    for output in outputs[:4]:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
