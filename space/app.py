"""Gradio demo for a Hugging Face Space (ZeroGPU): paste a ticket, get JSON fields.

Setup: create a Gradio Space, upload this folder (app.py, requirements.txt, README.md)
plus data/processed/schema.json, set the Space variables BASE_MODEL and ADAPTER_ID,
and choose ZeroGPU hardware in the Space settings.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

try:  # on Hugging Face ZeroGPU, a GPU is attached only while a @spaces.GPU function runs
    import spaces

    gpu = spaces.GPU
    ON_SPACES = True
except ImportError:  # running locally
    ON_SPACES = False

    def gpu(function):
        return function


BASE_MODEL = os.getenv("BASE_MODEL", "unsloth/Llama-3.2-3B-Instruct")
ADAPTER_ID = os.getenv("ADAPTER_ID", "<your-user>/ticket-extraction-llama3.2-3b-lora")
SCHEMA = json.loads(Path(__file__).with_name("schema.json").read_text())
FIELDS = ("type", "queue", "priority", "language")
SYSTEM = (
    "You extract fields from customer support tickets.\n"
    "Reply with ONE JSON object and nothing else. Use exactly these keys and only these values:\n"
    + "\n".join(f"- {f}: one of {json.dumps(SCHEMA[f], ensure_ascii=False)}" for f in FIELDS)
)  # must match tickets/prompts.py exactly: the model was trained on this prompt

device = "cuda" if ON_SPACES or torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
model = PeftModel.from_pretrained(model, ADAPTER_ID).to(device).eval()


@gpu
def extract(ticket: str) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ticket.strip()}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    text = tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    try:
        return json.dumps(json.loads(text[text.find("{") : text.rfind("}") + 1]), indent=2, ensure_ascii=False)
    except ValueError:
        return text


demo = gr.Interface(
    fn=extract,
    inputs=gr.Textbox(lines=10, label="Support ticket (English or German)"),
    outputs=gr.Code(language="json", label="Extracted fields"),
    title="Support ticket → JSON",
    description=f"{BASE_MODEL} fine-tuned with QLoRA to extract type, queue, priority and language.",
    examples=[
        [
            "Subject: Cannot log in\n\nSince this morning our whole team gets an error 500 when signing in. "
            "We cannot work. Please help urgently."
        ],
        [
            "Betreff: Rechnung doppelt\n\nHallo, ich wurde für meine Bestellung zweimal belastet. "
            "Bitte erstatten Sie einen Betrag."
        ],
    ],
)

if __name__ == "__main__":
    demo.launch()
