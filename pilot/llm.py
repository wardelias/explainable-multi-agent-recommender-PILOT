"""Run a Hugging Face chat model locally with plain `transformers`.

Decoding is greedy (do_sample=False): the same prompt always gives the same
answer. So in the pilot, the ONLY thing that varies between repeated runs of
the same persona is the order of the candidate list. That makes the
"same persona, shuffled candidates" comparison a clean noise floor.
"""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        # The free Colab/Kaggle T4 has no bf16 support -> use fp16 there.
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.bfloat16  # CPU: half the memory of fp32


class LocalLLM:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=pick_dtype(), device_map="auto"
        )
        self.model.eval()

    def generate(self, messages: list[dict], max_new_tokens: int = 256) -> dict:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen3.5: no hidden reasoning -> faster, JSON stays clean
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        seconds = time.perf_counter() - start
        new_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        return {
            "text": self.tokenizer.decode(new_ids, skip_special_tokens=True),
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(len(new_ids)),
            "seconds": round(seconds, 2),
        }
