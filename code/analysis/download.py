from dataclasses import dataclass

import tyro
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Config:
    model: str = "Qwen/Qwen3-8b"


args = tyro.cli(Config)
tokenizer = AutoTokenizer.from_pretrained(args.model)

hf_model = AutoModelForCausalLM.from_pretrained(
    args.model, torch_dtype="auto", device_map="auto"
)
hf_model.eval()
