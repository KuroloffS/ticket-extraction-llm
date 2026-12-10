# Fine-tuned Small LLM for Support-Ticket Extraction (QLoRA)

![CI](https://github.com/KuroloffS/ticket-extraction-llm/actions/workflows/ci.yml/badge.svg)

A 3B-parameter open model, fine-tuned with QLoRA on a free GPU, reads a customer support
ticket (English or German) and returns its **type, queue, priority and language** as JSON.
The project compares it with its own base model and with a large API model on accuracy,
latency and cost per 1,000 tickets, then serves it on CPU as a 4-bit GGUF.

<!-- Add after publishing: **Model:** huggingface.co/<hf-user>/ticket-extraction-llama3.2-3b-lora | **Demo:** <Space URL> -->

**Stack:** PyTorch, Hugging Face Transformers, PEFT (LoRA/QLoRA), TRL, Unsloth, bitsandbytes, llama.cpp (GGUF), OpenAI-compatible APIs, Gradio, pytest

## Results

_In progress:_ JSON validity, exact match, field macro-F1, latency and cost per 1,000 tickets for the fine-tuned model, its base model, a 4-bit CPU build and a large API model (the same 300 test tickets for each) will be added here.

<!--
Fill in with `python -m tickets.evaluate --compare` after the steps below (same 300 test tickets for every row).

| Model | JSON valid | Exact match | Field macro-F1 | p50 latency | Cost / 1k tickets |
| --- | --- | --- | --- | --- | --- |
| Majority class (floor) | 100% | _…_ | _…_ | 0 ms | $0 |
| Llama 3.2 3B, prompted (base) | _…_ | _…_ | _…_ | _…_ | _…_ |
| **Llama 3.2 3B + LoRA (this project)** | _…_ | _…_ | _…_ | _…_ | _…_ |
| Same model, GGUF Q4_K_M on CPU | _…_ | _…_ | _…_ | _…_ | _…_ |
| `<large API model>`, prompted | _…_ | _…_ | _…_ | _…_ | _…_ |
-->

## Architecture

```mermaid
flowchart LR
    D[(HF dataset<br/>61k tickets EN/DE)] --> P[prepare.py<br/>clean labels, split, chat format]
    P --> N[Unsloth notebook<br/>Kaggle/Colab T4, QLoRA]
    N --> A[LoRA adapter<br/>Hugging Face Hub]
    N --> G[GGUF Q4_K_M]
    G --> L[llama.cpp server<br/>CPU, OpenAI-compatible]
    A --> S[Gradio Space<br/>ZeroGPU]
    P --> E[evaluate.py<br/>same prompt, same test set]
    L --> E
    API[Large API model] --> E
    N -->|base + fine-tuned scores| E
    E --> R[results/comparison.md]
```

## How to run (in order)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
make test                 # offline tests
make data                 # downloads and prepares the dataset into data/processed
make baseline             # majority-class floor
cp .env.example .env      # add your API model + prices
make eval-api             # large API model on 300 test tickets
```

1. **Train on a free GPU.** Open `notebooks/finetune_unsloth.ipynb` in Kaggle or Colab with a T4 GPU and run all cells. It scores the base model, fine-tunes, scores again, saves the adapter, and exports a GGUF. Download `results.zip` and copy the JSON files into `results/`.
2. **Serve on CPU.** Install [llama.cpp](https://github.com/ggml-org/llama.cpp), download the GGUF, then `llama-server -m <file>.gguf --jinja --port 8080` and `make eval-local`.
3. **Compare.** `make compare` writes the table to `results/comparison.md`.
4. **Publish.** Copy `MODEL_CARD.md` to the Hugging Face model repo as its README and fill it in. Optional demo: create a Gradio Space, upload `space/` plus `data/processed/schema.json`, set `ADAPTER_ID`, pick ZeroGPU hardware.

No GPU notebook? `python -m tickets.train_sft --model meta-llama/Llama-3.2-3B-Instruct --load-in-4bit` does the same training with plain Hugging Face TRL + PEFT on any CUDA GPU.

## Project structure

```
src/tickets/
  data.py        load, clean labels (rare queues -> "Other"), split, JSONL helpers
  prompts.py     the one prompt used for training, evaluation and serving
  prepare.py     writes data/processed/{train,val,test,sft_train,sft_val}.jsonl + schema.json
  parsing.py     pulls JSON out of model output, validates keys and allowed values
  metrics.py     JSON validity, exact match, per-field accuracy and macro-F1
  predict.py     OpenAI-compatible (API, llama.cpp, Ollama, vLLM), Hugging Face, majority baseline
  evaluate.py    runs a predictor, measures latency and cost, writes results/*.json, comparison table
  train_sft.py   TRL + PEFT LoRA/QLoRA training (any GPU)
scripts/build_notebook.py     source of notebooks/finetune_unsloth.ipynb
space/                         Gradio app for a Hugging Face Space
MODEL_CARD.md                  model card template
tests/                         10 tests, including 2 real training steps of a tiny model on CPU
```

## How it works

Read in this order: `prompts.py` → `prepare.py` → `parsing.py` → `metrics.py` → `evaluate.py` → the notebook → `train_sft.py`.

1. **Why fine-tune a small model?** For a narrow, repetitive task, a 3B model that learned the exact format can match a much larger prompted model at a fraction of the cost and latency, and it can run on your own hardware (no data leaves the company).
2. **One prompt everywhere.** `prompts.py` lists the allowed values for each field. Training, evaluation and the demo all build the prompt with the same function; a different prompt at serving time would quietly lower accuracy.
3. **LoRA.** Instead of updating all 3 billion weights, LoRA trains small low-rank matrices added to the attention and MLP layers (well under 1% of the parameters). The result is an "adapter" of tens of MB that sits on top of the frozen base model.
4. **QLoRA.** The frozen base model is loaded in 4-bit (NF4), so a 3B model fits easily in a free T4's 16 GB. The adapter is trained in 16-bit.
5. **Completion-only loss.** The model is trained to write the JSON answer, not to predict the ticket text. `train_on_responses_only` (Unsloth) and `completion_only_loss` (TRL) mask the prompt tokens.
6. **Evaluation.** Every model gets the same 300 test tickets. JSON validity checks the format; exact match needs all four fields right; macro-F1 averages per class, so rare queues count as much as common ones. The majority baseline shows what "no learning" scores.
7. **Cost.** API models: tokens × price per million. Your own model: hardware cost per hour × time spent. Both are reported per 1,000 tickets.
8. **GGUF.** llama.cpp's file format with 4-bit weights (Q4_K_M): roughly a quarter of the 16-bit size, fast on CPU. `llama-server` exposes an OpenAI-compatible API, so the same evaluation code measures it.

## Limitations and next steps

- Labels in the dataset are noisy, especially priority; read some failures before blaming the model.
- Try Qwen3 4B or Gemma 3 4B (change `MODEL_NAME` in the notebook) and compare.
- Serve with vLLM on a GPU and measure throughput with many parallel requests.
- Add constrained decoding (JSON schema / grammar) so invalid JSON becomes impossible.

## Data and license

[Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets), CC BY-NC 4.0 (non-commercial use only). The fine-tuned adapter also follows the base model's license.

## More projects

[Real-time Fraud Detection API](https://github.com/KuroloffS/fraud-detection-api) · [Document Q&A Assistant (RAG)](https://github.com/KuroloffS/rag-doc-assistant) · [AI Data-Analyst Agent (LangGraph + MCP)](https://github.com/KuroloffS/data-analyst-agent) · [Visual Defect Detection on CPU (ONNX INT8)](https://github.com/KuroloffS/defect-detection-onnx)
