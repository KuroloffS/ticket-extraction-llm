"""Generate notebooks/finetune_unsloth.ipynb from the cells below (edit here, then re-run).

python scripts/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    (
        "markdown",
        """# Fine-tune a small LLM to turn support tickets into JSON (Unsloth + QLoRA)

Runs on a **free GPU**:
- **Kaggle**: Settings → Accelerator → *GPU T4*, and turn **Internet on** (needs a phone-verified account).
- **Google Colab**: Runtime → Change runtime type → *T4 GPU*.

Steps:
1. Get the project code and prepare the data (same files as on your laptop).
2. Load Llama 3.2 3B Instruct in 4-bit and add LoRA adapters.
3. Score the **base** model with the project's evaluation code.
4. Fine-tune (the loss is computed on the JSON answer only).
5. Score the **fine-tuned** model, save the adapter, export a 4-bit GGUF for CPU serving.

Copy the files in `results/` back into your repo at the end.""",
    ),
    (
        "code",
        """# 1. Install Unsloth (takes a few minutes)
!pip install -q unsloth""",
    ),
    (
        "code",
        """# 2. Project code + data. Push your repo to GitHub first and put its URL here
#    (or upload the repo as a Kaggle dataset and `%cd` into it).
REPO_URL = "https://github.com/KuroloffS/ticket-extraction-llm.git"

import os, sys
if not os.path.exists("project"):
    !git clone -q {REPO_URL} project
%cd project
sys.path.insert(0, "src")                        # for imports in this notebook
os.environ["PYTHONPATH"] = os.path.abspath("src")  # for the `!python -m ...` commands

# 3,000 training tickets keeps the run short on a T4; raise --max-train for better scores
!python -m tickets.prepare --source hf --max-train 3000 --val-size 500 --test-size 1000""",
    ),
    (
        "code",
        """# 3. Load the base model in 4-bit and attach LoRA adapters
import torch
from unsloth import FastLanguageModel

MODEL_NAME = "unsloth/Llama-3.2-3B-Instruct"   # or "unsloth/Qwen3-4B-Instruct-2507", "unsloth/gemma-3-4b-it"
MAX_SEQ_LENGTH = 1024

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
model.print_trainable_parameters()""",
    ),
    (
        "code",
        """# 4. A predictor that plugs the Unsloth model into the project's evaluation code
import json, time
from tickets.data import read_jsonl
from tickets.evaluate import compare, run_evaluation, save_result
from tickets.predict import Generation

schema = json.load(open("data/processed/schema.json"))
test = read_jsonl("data/processed/test.jsonl")
EVAL_LIMIT = 300  # more examples = more reliable numbers, but slower


class UnslothPredictor:
    def __init__(self, model, tokenizer, name):
        self.model, self.tokenizer, self.name = model, tokenizer, name

    def generate(self, messages):
        started = time.perf_counter()
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to("cuda")
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=96, do_sample=False, use_cache=True)
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return Generation(
            text=self.tokenizer.decode(new_tokens, skip_special_tokens=True),
            latency_ms=(time.perf_counter() - started) * 1000,
            input_tokens=int(inputs["input_ids"].shape[1]),
            output_tokens=int(new_tokens.shape[0]),
        )""",
    ),
    (
        "code",
        """# 5. Score the base model BEFORE training (fresh LoRA weights change nothing yet)
FastLanguageModel.for_inference(model)
base = run_evaluation(UnslothPredictor(model, tokenizer, MODEL_NAME), test[:EVAL_LIMIT], schema, "base-3b")
save_result(base, "results")
print(json.dumps(base["metrics"], indent=2))""",
    ),
    (
        "code",
        """# 6. Training data: chat template applied to prompt + answer
from datasets import load_dataset

FastLanguageModel.for_training(model)
dataset = load_dataset("json", data_files="data/processed/sft_train.jsonl", split="train")
dataset = dataset.map(
    lambda ex: {"text": tokenizer.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False)},
    remove_columns=dataset.column_names,
)
print(dataset[0]["text"][-400:])""",
    ),
    (
        "code",
        """# 7. Trainer. train_on_responses_only masks the prompt, so the loss covers only the JSON answer.
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        num_train_epochs=1,
        learning_rate=2e-4,
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="outputs",
        report_to="none",  # "wandb" to track the run in Weights & Biases
    ),
)

TURN_MARKERS = {  # where user and assistant turns start, per model family
    "llama": ("<|start_header_id|>user<|end_header_id|>\\n\\n", "<|start_header_id|>assistant<|end_header_id|>\\n\\n"),
    "qwen": ("<|im_start|>user\\n", "<|im_start|>assistant\\n"),
    "gemma": ("<start_of_turn>user\\n", "<start_of_turn>model\\n"),
}
family = next(name for name in TURN_MARKERS if name in MODEL_NAME.lower())
trainer = train_on_responses_only(trainer, instruction_part=TURN_MARKERS[family][0], response_part=TURN_MARKERS[family][1])""",
    ),
    (
        "code",
        """# 8. Train (watch the loss go down)
stats = trainer.train()
print(f"Training took {stats.metrics['train_runtime'] / 60:.1f} minutes")""",
    ),
    (
        "code",
        """# 9. Score the fine-tuned model on the same test tickets
FastLanguageModel.for_inference(model)
tuned = run_evaluation(UnslothPredictor(model, tokenizer, MODEL_NAME + " + LoRA"), test[:EVAL_LIMIT], schema,
                       "finetuned-3b")
save_result(tuned, "results")
print(compare("results"))""",
    ),
    (
        "code",
        """# 10. Save the adapter, and push it to the Hugging Face Hub (optional)
model.save_pretrained("lora_model")
tokenizer.save_pretrained("lora_model")

HF_REPO = "<your-user>/ticket-extraction-llama3.2-3b-lora"
HF_TOKEN = None
try:  # Kaggle: Add-ons -> Secrets -> HF_TOKEN
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    try:  # Colab: key icon -> Secrets -> HF_TOKEN
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception:
        pass

if HF_TOKEN and "<your-user>" not in HF_REPO:
    model.push_to_hub(HF_REPO, token=HF_TOKEN)
    tokenizer.push_to_hub(HF_REPO, token=HF_TOKEN)
    print(f"https://huggingface.co/{HF_REPO}")""",
    ),
    (
        "code",
        """# 11. Export a 4-bit GGUF to run on CPU with llama.cpp or Ollama (takes several minutes)
model.save_pretrained_gguf("gguf_model", tokenizer, quantization_method="q4_k_m")
if HF_TOKEN and "<your-user>" not in HF_REPO:
    model.push_to_hub_gguf(HF_REPO + "-GGUF", tokenizer, quantization_method="q4_k_m", token=HF_TOKEN)
!ls -lh gguf_model""",
    ),
    (
        "code",
        """# 12. Download these and copy them into your repo's results/ folder
!zip -qr results.zip results
print("Download results.zip (Kaggle: Output panel, Colab: Files panel)")""",
    ),
    (
        "markdown",
        """## Next steps on your laptop

1. Copy `results/*.json` into the repo's `results/` folder.
2. Serve the GGUF on CPU: `llama-server -m gguf_model/<file>.gguf --jinja --port 8080`.
3. Measure it: `python -m tickets.evaluate --predictor openai --base-url http://localhost:8080/v1 --model local --name finetuned-gguf-q4 --limit 300`.
4. `python -m tickets.evaluate --compare` and paste the table into the README.""",
    ),
]


def build() -> dict:
    cells = []
    for i, (kind, source) in enumerate(CELLS):
        lines = source.splitlines(keepends=True)
        cell = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": lines}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    out = ROOT / "notebooks" / "finetune_unsloth.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")
