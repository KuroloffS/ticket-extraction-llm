"""LoRA / QLoRA fine-tuning with Hugging Face TRL + PEFT (works on any CUDA GPU).

The Unsloth notebook (notebooks/) is faster on a free T4; this script is the plain
Hugging Face version of the same training, useful on other GPUs and for understanding.

Usage:
    python -m tickets.train_sft --model meta-llama/Llama-3.2-3B-Instruct --load-in-4bit
    python -m tickets.train_sft --model Qwen/Qwen3-4B-Instruct-2507 --epochs 1 --push-to-hub you/ticket-lora
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path


def train(
    model_name: str,
    data_dir: str | Path = "data/processed",
    output_dir: str | Path = "outputs/lora",
    epochs: float = 1.0,
    max_steps: int = -1,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    max_length: int = 1024,
    load_in_4bit: bool = False,
    report_to: str = "none",
    push_to_hub: str | None = None,
) -> Path:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    data_dir, output_dir = Path(data_dir), Path(output_dir)
    files = {"train": str(data_dir / "sft_train.jsonl")}
    if (data_dir / "sft_val.jsonl").exists():
        files["validation"] = str(data_dir / "sft_val.jsonl")
    dataset = load_dataset("json", data_files=files)

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization = None
    if load_in_4bit:  # QLoRA: frozen base weights in 4-bit NF4, LoRA adapters trained in 16-bit
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization,
        device_map="auto" if cuda else None,
        dtype=(torch.bfloat16 if bf16 else torch.float16) if cuda else torch.float32,
    )

    peft_config = LoraConfig(
        r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
    )
    has_validation = "validation" in dataset
    # transformers 5 folded warmup_ratio into warmup_steps (a float below 1 is a ratio)
    warmup = (
        {"warmup_ratio": 0.03}
        if "warmup_ratio" in inspect.signature(SFTConfig.__init__).parameters
        else {"warmup_steps": 0.03}
    )
    config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        **warmup,
        logging_steps=10,
        eval_strategy="steps" if has_validation else "no",
        eval_steps=100,
        save_strategy="no",
        max_length=max_length,
        completion_only_loss=True,  # learn to write the JSON, not to repeat the ticket
        bf16=bf16,
        fp16=cuda and not bf16,
        use_cpu=not cuda,
        report_to=report_to,
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"] if has_validation else None,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(output_dir))  # saves only the LoRA adapter (a few MB to ~100 MB)
    tokenizer.save_pretrained(str(output_dir))
    if push_to_hub:
        trainer.model.push_to_hub(push_to_hub)
        tokenizer.push_to_hub(push_to_hub)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--output", default="outputs/lora")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--load-in-4bit", action="store_true", help="QLoRA (needs bitsandbytes + CUDA)")
    parser.add_argument("--report-to", default="none", help='"wandb" or "mlflow" to track the run')
    parser.add_argument("--push-to-hub", default=None, help="your-user/repo-name")
    args = parser.parse_args()
    path = train(
        args.model,
        args.data,
        args.output,
        args.epochs,
        args.max_steps,
        args.batch_size,
        args.grad_accum,
        args.learning_rate,
        args.lora_r,
        args.max_length,
        args.load_in_4bit,
        args.report_to,
        args.push_to_hub,
    )
    print(f"Adapter saved to {path}")


if __name__ == "__main__":
    main()
