"""The prompt, used identically for training, evaluation and serving."""

from __future__ import annotations

import json

from tickets import FIELDS

SYSTEM_TEMPLATE = """You extract fields from customer support tickets.
Reply with ONE JSON object and nothing else. Use exactly these keys and only these values:
{fields}"""


def system_prompt(schema: dict[str, list[str]]) -> str:
    lines = [f"- {field}: one of {json.dumps(schema[field], ensure_ascii=False)}" for field in FIELDS]
    return SYSTEM_TEMPLATE.format(fields="\n".join(lines))


def build_messages(text: str, schema: dict[str, list[str]]) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt(schema)},
        {"role": "user", "content": text},
    ]


def target_json(label: dict[str, str]) -> str:
    """The exact string the model learns to write: fixed key order, compact."""
    return json.dumps({field: label[field] for field in FIELDS}, ensure_ascii=False)


def sft_example(record: dict, schema: dict[str, list[str]]) -> dict:
    """Prompt-completion format for TRL: the loss is computed on the completion only."""
    return {
        "prompt": build_messages(record["text"], schema),
        "completion": [{"role": "assistant", "content": target_json(record["label"])}],
    }
