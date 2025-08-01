import re

import torch
from vllm import LLM, SamplingParams


system_prompt = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


def format_output(text: str):
    match = re.search(r"\\boxed\{.*?\}(.*?)($|\n|---)", text, re.DOTALL)
    if match:
        return text[: match.end()]
    return text.removesuffix("\n")


def generate_reasonings(
    questions: list[str],
    n: int = 8,
    max_tokens: int = 8192,
    model: str = "Qwen/Qwen3-8b",
) -> list[list[tuple[str, str]]]:
    prompt = [system_prompt + f"\n\n{q}" for q in questions]
    total_num_gpus = torch.cuda.device_count()
    tp_size = 4
    if total_num_gpus <= 1:
        tp_size = 1
    elif total_num_gpus <= 2:
        tp_size = 2
    llm = LLM(model=model, tensor_parallel_size=tp_size)
    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        max_tokens=max_tokens,
        n=n,
    )
    outputs = llm.generate(prompt, sampling_params)
    out_texts = [
        [(o.prompt, format_output(v.text)) for v in o.outputs] for o in outputs
    ]
    del llm
    return out_texts
