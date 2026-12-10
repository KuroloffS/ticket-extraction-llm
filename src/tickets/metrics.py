"""Scores for structured extraction."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score

from tickets import FIELDS
from tickets.parsing import ParsedOutput

INVALID = "__invalid__"


def score(outputs: list[ParsedOutput], golds: list[dict[str, str]]) -> dict:
    """JSON validity, exact match (all four fields right), and per-field accuracy / macro-F1.

    Macro-F1 averages over classes, so rare queues count as much as common ones.
    """
    if len(outputs) != len(golds):
        raise ValueError("outputs and golds must have the same length")
    per_field = {}
    for name in FIELDS:
        y_true = [g[name] for g in golds]
        y_pred = [o.fields.get(name) or INVALID for o in outputs]
        labels = sorted(set(y_true))
        per_field[name] = {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        }
    exact = [all(o.fields.get(f) == g[f] for f in FIELDS) for o, g in zip(outputs, golds, strict=True)]
    n = max(len(golds), 1)
    return {
        "examples": len(golds),
        "json_valid_rate": round(sum(o.valid_json for o in outputs) / n, 4),
        "schema_valid_rate": round(sum(o.valid_schema for o in outputs) / n, 4),
        "exact_match": round(sum(exact) / n, 4),
        "field_macro_f1": round(sum(v["macro_f1"] for v in per_field.values()) / len(FIELDS), 4),
        "per_field": per_field,
    }
