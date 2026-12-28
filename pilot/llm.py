"""Serving (board frame 1): one local Hugging Face model shared by every agent.

Board settings kept: JSON schema, temperature 0 (greedy decoding), thinking off.
Both models run with plain transformers, and Outlines enforces the JSON schema (the
board's "vLLM or Outlines plus Pydantic"): the 4B dev model on a CPU or one T4, the 9B
model of the final runs split over all GPUs of the machine. vLLM would only be faster.

With greedy decoding the same prompt always gives the same answer, so between
two runs of the same persona the ONLY thing that changes is the candidate
order. That is what makes "same persona, other order" a clean noise floor.
"""

import json
import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalLLM:
    """dtype: bf16 is the format Qwen was trained in, and all answers so far were made with it. A T4 has
    no bf16 hardware and only emulates it, so "float16" may be faster there (run32m --float16 tests it)."""

    def __init__(self, model_id: str, constrained: bool = True, dtype: str = "bfloat16"):
        self.model_id = model_id
        self.constrained = constrained
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=getattr(torch, dtype), device_map="auto"
        )
        self.model.eval()
        self.model.get_output_embeddings().register_forward_hook(self._check_scores)
        gpus = torch.cuda.device_count()
        self.hardware = (f"{gpus} x " * (gpus > 1) + torch.cuda.get_device_name(0) if gpus
                         else f"CPU, {torch.get_num_threads()} threads")
        self._generators: dict[str, object] = {}
        self._outlines_model = None
        # One model, several agents: LangGraph may call agents in parallel threads,
        # so generation is serialised (results do not depend on call order).
        self.lock = threading.Lock()

    def _check_scores(self, module, inputs, scores) -> None:
        """fp16 numbers can overflow. The JSON schema would still turn that into a valid list, so stop."""
        if not torch.isfinite(scores).all():
            raise RuntimeError(f"The scores of {self.model_id} are not finite in {self.dtype}. Use bfloat16.")

    def prompt_text(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def _generator(self, schema: dict):
        key = json.dumps(schema, sort_keys=True)
        if key not in self._generators:
            import outlines
            from outlines.types import JsonSchema

            if self._outlines_model is None:
                self._outlines_model = outlines.from_transformers(self.model, self.tokenizer)
            # compact JSON: at most one space between tokens -> fewer tokens to generate
            output_type = JsonSchema(json.dumps(schema), whitespace_pattern=r"[ ]?")
            self._generators[key] = outlines.Generator(self._outlines_model, output_type)
        return self._generators[key]

    def generate(self, messages: list[dict], schema: dict | None = None, max_new_tokens: int = 200) -> dict:
        prompt = self.prompt_text(messages)
        prompt_tokens = len(self.tokenizer(prompt)["input_ids"])
        with self.lock:
            start = time.perf_counter()
            if self.constrained and schema is not None:
                text = self._generator(schema)(prompt, max_new_tokens=max_new_tokens, do_sample=False)
            else:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
                with torch.no_grad():
                    ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                text = self.tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            seconds = time.perf_counter() - start
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "output_tokens": len(self.tokenizer(text)["input_ids"]),
            "seconds": round(seconds, 2),
            "constrained": bool(self.constrained and schema is not None),
        }
