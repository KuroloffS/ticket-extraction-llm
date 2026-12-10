---
title: Support Ticket to JSON
emoji: 🎫
colorFrom: indigo
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-nc-4.0
short_description: A fine-tuned small LLM extracts ticket fields as JSON
---

Paste a customer support ticket (English or German). A Llama 3.2 3B model fine-tuned with
QLoRA returns its type, queue, priority and language as JSON.

Code, training notebook and evaluation: `https://github.com/KuroloffS/ticket-extraction-llm`
