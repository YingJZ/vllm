import argparse
import json
import random
import time
import numpy as np
import torch
from vllm import LLM, SamplingParams
import os

os.environ["ARKVALE_PAGE_BUDGET"] = str(2048 // 16)
os.environ["ENABLE_ARKVALE"] = "1"
os.environ["DISABLE_BENCHMARK_OUTPUT"] = "1"

def generate_prompt_landmark(n_garbage, loc):
    """
    生成一个带有passkey的文本，passkey被插入在随机位置。

    Args:
        n_garbage (int): 垃圾文本的长度。
        loc (float): passkey插入的位置，在0到1之间。

    Returns:
        tuple: 包含完整prompt、问题和答案的元组。
    """
    n_garbage_prefix = int(n_garbage * loc)
    n_garbage_suffix = n_garbage - n_garbage_prefix

    task_description = "There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. I will quiz you about the important information there."
    garbage = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
    garbage_inf = " ".join([garbage] * 2000)
    assert len(garbage_inf) >= n_garbage, f"n_garbage is too large, please increase the multiplier in the garbage string"

    garbage_prefix = garbage_inf[:n_garbage_prefix]
    garbage_suffix = garbage_inf[:n_garbage_suffix]
    pass_key = random.randint(1, 50000)
    information_line = f"The pass key is {pass_key}. Remember it. {pass_key} is the pass key."
    final_question = "What is the pass key? The pass key is"
    
    lines = [task_description, garbage_prefix, information_line, garbage_suffix, final_question]
    prompt = "\n".join(lines)
    
    return prompt, str(pass_key)

def passkey_retrieval_test(llm, tokenizer, n_garbage=10000, loc=0.5):
    """
    执行一次passkey检索测试。

    Args:
        llm (vllm.LLM): vllm模型实例。
        tokenizer: 模型的分词器。
        n_garbage (int): 垃圾文本的长度。
        loc (float): passkey插入的位置。

    Returns:
        tuple: (是否正确, prompt的token长度)
    """
    prompt, answer = generate_prompt_landmark(n_garbage, loc)
    
    # vllm的generate方法会自动处理分词
    token_count = len(tokenizer.encode(prompt))
    
    # 设置采样参数
    # 这里我们希望模型能准确地生成答案，所以temperature设为0
    sampling_params = SamplingParams(temperature=0, max_tokens=len(tokenizer.encode(answer)) + 2) 

    # vllm可以一次性处理多个prompt，这里我们只传入一个
    outputs = llm.generate([prompt], sampling_params)

    # 获取生成的结果
    generated_text = outputs[0].outputs[0].text.strip().split(".")[0]

    answer = answer
    
    is_correct = generated_text == answer

    print("-" * 20)
    print(f"Prompt length: {token_count} tokens")
    print(f"Passkey Location: {loc*100:.1f}%")
    print(f"Correct answer: {answer}")
    print(f"Model output: {generated_text}")
    print(f"Correct: {is_correct}")
    print("-" * 20)

    return is_correct, token_count


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        type=str,
        default="ckpts/llama-3.2-1B-Instruct",
        help="vllm支持的模型路径，可以是本地路径或HuggingFace Hub上的模型名"
    )
    ap.add_argument("--num-tests", type=int, default=30, help="在每个长度上测试的次数")
    ap.add_argument("--max-model-len", type=int, default=32768, help="模型支持的最大上下文长度")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6, help="GPU显存使用率")
    ap.add_argument("--block-size", type=int, default=16, help="vllm的block size")
    ap.add_argument(
        "--n-garbages", type=int, nargs="+", default=[10000, 20000],
        help="要测试的垃圾文本长度列表"
    )
    return ap.parse_args()


def main():
    seed_everything(42)
    args = parse_args()

    # 初始化vllm模型
    llm = LLM(
        model=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        block_size=args.block_size,
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    
    # vllm.LLM对象没有直接暴露tokenizer，但我们可以从get_tokenizer()获取
    tokenizer = llm.get_tokenizer()

    results = {}

    for n_garbage in args.n_garbages:
        print(f"\n===== Testing with n_garbage = {n_garbage} =====\n")
        
        # 确保prompt长度不超过模型最大长度
        # 预留一些空间给passkey和问题
        if n_garbage > args.max_model_len - 500:
            print(f"Skipping n_garbage={n_garbage} as it's too close to max_model_len={args.max_model_len}")
            continue
            
        passed_tests = 0
        total_tokens = 0
        
        test_locations = np.linspace(0, 1, args.num_tests)
        wrong_locations = []
        
        for i, loc in enumerate(test_locations):
            is_correct, len_tokens = passkey_retrieval_test(
                llm,
                tokenizer,
                n_garbage=n_garbage,
                loc=loc,
            )
            if is_correct:
                passed_tests += 1
            else:
                wrong_locations.append(loc)
            total_tokens = len_tokens # 每次测试的token数大致相同
        
        accuracy = (passed_tests / args.num_tests) * 100
        results[n_garbage] = {
            "accuracy": accuracy,
            "passed_tests": passed_tests,
            "total_tests": args.num_tests,
            "prompt_length": total_tokens,
            "wrong_locations": wrong_locations
        }
        print(f"\nAccuracy for n_garbage={n_garbage}: {accuracy:.2f}%")

    print("\n\n===== Final Results =====")
    print(json.dumps(results, indent=4))
    
    # 将结果保存到文件
    # output_filename = f"vllm_passkey_results_{args.model.replace('/', '_')}.json"
    # with open(output_filename, 'w') as f:
    #     json.dump(results, f, indent=4)
    # print(f"Results saved to {output_filename}")


if __name__ == "__main__":
    main()