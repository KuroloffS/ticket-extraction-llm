"""Turn raw model output into fields, and decide whether it is valid."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from tickets import FIELDS


@dataclass
class ParsedOutput:
    fields: dict[str, str | None] = field(default_factory=dict)
    valid_json: bool = False  # output contained a JSON object
    valid_schema: bool = False  # ...with every key present and every value allowed


def extract_json_object(text: str) -> dict | None:
    """First balanced {...} block in the text (handles ```json fences and chatter around it)."""
    start = text.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for end in range(start, len(text)):
            char = text[end]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : end + 1])
                        return value if isinstance(value, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_output(text: str, schema: dict[str, list[str]]) -> ParsedOutput:
    obj = extract_json_object(text or "")
    if obj is None:
        return ParsedOutput(fields={f: None for f in FIELDS})
    canonical = {f: {v.lower(): v for v in schema[f]} for f in FIELDS}
    values = {}
    for name in FIELDS:
        raw = obj.get(name)
        values[name] = canonical[name].get(str(raw).strip().lower()) if raw is not None else None
    return ParsedOutput(fields=values, valid_json=True, valid_schema=all(v is not None for v in values.values()))
