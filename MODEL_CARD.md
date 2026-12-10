---
base_model: unsloth/Llama-3.2-3B-Instruct
library_name: peft
license: llama3.2
datasets:
  - Tobi-Bueck/customer-support-tickets
language:
  - en
  - de
pipeline_tag: text-generation
tags:
  - lora
  - qlora
  - unsloth
  - information-extraction
  - customer-support
---

# Ticket extraction LoRA for Llama 3.2 3B Instruct

<!-- Copy this file to the Hugging Face model repo as README.md and fill in the brackets. -->

A LoRA adapter that turns a customer support ticket (English or German) into JSON:

```json
{"type": "incident", "queue": "Technical Support", "priority": "high", "language": "en"}
```

## Results

Test set: [N] held-out tickets. Field macro-F1 averages the macro-F1 of the four fields.

| Model | JSON valid | Exact match | Field macro-F1 | p50 latency | Cost / 1k tickets |
| --- | --- | --- | --- | --- | --- |
| Llama 3.2 3B base (prompted) | [ ] | [ ] | [ ] | [ ] | [ ] |
| **This adapter** | [ ] | [ ] | [ ] | [ ] | [ ] |
| [Large API model] (prompted) | [ ] | [ ] | [ ] | [ ] | [ ] |
| This model, GGUF Q4_K_M on CPU | [ ] | [ ] | [ ] | [ ] | [ ] |

## Training

- Method: QLoRA (4-bit NF4 base, LoRA r=16 on all attention and MLP projections) with Unsloth and TRL
- Data: [N] tickets from Tobi-Bueck/customer-support-tickets; rare queues merged into "Other"
- Loss on the assistant's JSON answer only; 1 epoch; learning rate 2e-4; hardware: [Kaggle/Colab T4]

## Intended use and limits

- Routing and triage of support tickets similar to the training data (IT and customer-service topics).
- The label set is fixed: unseen queues are mapped to the closest known one or "Other".
- Priority is subjective in the source labels; expect lower scores on it than on language or type.
- Not for decisions without human review.

## License

The adapter follows the base model's license (Llama 3.2 Community License). The training data is
CC BY-NC 4.0, so commercial use is not allowed.
