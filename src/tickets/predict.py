"""Predictors: anything that turns chat messages into text, with timing and token counts.

* OpenAICompatiblePredictor - big API models (Gemini, Groq, OpenAI...) AND your own model
  served by llama.cpp (`llama-server`), Ollama or vLLM, which all speak the same API.
* HFPredictor - a Hugging Face model (+ optional LoRA adapter) on your own GPU.
* MajorityPredictor - always the most common label; the floor every model must beat.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from tickets import FIELDS


@dataclass
class Generation:
    text: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0


class Predictor(Protocol):
    name: str

    def generate(self, messages: list[dict]) -> Generation: ...


class OpenAICompatiblePredictor:
    def __init__(
        self, model: str, base_url: str | None = None, api_key: str | None = None, max_tokens: int = 128, client=None
    ):
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url or None, api_key=api_key or "not-needed", max_retries=3, timeout=120)
        self.client = client
        self.model = model
        self.name = model
        self.max_tokens = max_tokens

    def generate(self, messages: list[dict]) -> Generation:
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0, max_tokens=self.max_tokens
        )
        latency = (time.perf_counter() - started) * 1000
        usage = getattr(response, "usage", None)
        return Generation(
            text=response.choices[0].message.content or "",
            latency_ms=latency,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


class HFPredictor:
    """Runs a model locally with transformers. Needs requirements-train.txt and ideally a GPU."""

    def __init__(
        self, model_name: str, adapter: str | None = None, load_in_4bit: bool = False, max_new_tokens: int = 128
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quantization = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16) if load_in_4bit else None
        )
        try:  # adapters saved by train_sft.py include the tokenizer; Hub adapters may not
            self.tokenizer = AutoTokenizer.from_pretrained(adapter or model_name)
        except (OSError, ValueError):
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization,
            device_map="auto" if torch.cuda.is_available() else None,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.name = f"{model_name}+{adapter}" if adapter else model_name
        self.max_new_tokens = max_new_tokens

    def generate(self, messages: list[dict]) -> Generation:
        import torch

        started = time.perf_counter()
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return Generation(
            text=self.tokenizer.decode(new_tokens, skip_special_tokens=True),
            latency_ms=(time.perf_counter() - started) * 1000,
            input_tokens=int(inputs["input_ids"].shape[1]),
            output_tokens=int(new_tokens.shape[0]),
        )


class MajorityPredictor:
    name = "majority-class"

    def __init__(self, train_labels: list[dict[str, str]]):
        self.answer = {f: Counter(label[f] for label in train_labels).most_common(1)[0][0] for f in FIELDS}

    def generate(self, messages: list[dict]) -> Generation:
        return Generation(text=json.dumps(self.answer), latency_ms=0.0)
