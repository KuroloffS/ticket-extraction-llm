"""Load the customer-support-tickets dataset, clean the labels, split, and save JSONL files.

Dataset: Tobi-Bueck/customer-support-tickets on Hugging Face (CC BY-NC 4.0; English and
German tickets with type, queue, priority and language labels).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from tickets import FIELDS

HF_DATASET = "Tobi-Bueck/customer-support-tickets"
OTHER_QUEUE = "Other"


def load_raw(source: str) -> pd.DataFrame:
    """`hf` downloads from Hugging Face; otherwise a local .csv / .jsonl / .parquet path."""
    if source == "hf":
        from datasets import load_dataset

        return load_dataset(HF_DATASET, split="train").to_pandas()
    path = Path(source)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix in (".jsonl", ".json"):
        return pd.read_json(path, lines=path.suffix == ".jsonl")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path}")


def _clean_text(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize(df: pd.DataFrame, top_queues: int = 10, max_chars: int = 2000) -> pd.DataFrame:
    """One row per ticket: text + the four labels, cleaned.

    Rare queues are merged into "Other" so every class has enough examples to learn from.
    """
    required = ["body", *FIELDS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    out = pd.DataFrame()
    subject = df["subject"].map(_clean_text) if "subject" in df.columns else pd.Series("", index=df.index)
    body = df["body"].map(_clean_text)
    out["text"] = [(f"Subject: {s}\n\n{b}" if s else b)[:max_chars] for s, b in zip(subject, body, strict=True)]
    out["type"] = df["type"].map(_clean_text).str.lower()
    out["priority"] = df["priority"].map(_clean_text).str.lower()
    out["language"] = df["language"].map(_clean_text).str.lower()
    out["queue"] = df["queue"].map(_clean_text)

    out = out[(out["text"].str.len() > 20) & (out[list(FIELDS)] != "").all(axis=1)].copy()
    keep = set(out["queue"].value_counts().index[:top_queues])
    out.loc[~out["queue"].isin(keep), "queue"] = OTHER_QUEUE
    return out.drop_duplicates(subset="text").reset_index(drop=True)


def build_schema(df: pd.DataFrame) -> dict[str, list[str]]:
    """Allowed values per field, taken from the training data."""
    return {field: sorted(df[field].unique().tolist()) for field in FIELDS}


def split(df: pd.DataFrame, val_size: int, test_size: int, max_train: int | None, seed: int = 42):
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if len(shuffled) <= val_size + test_size:
        raise ValueError("Not enough rows for the requested validation and test sizes")
    test = shuffled.iloc[:test_size]
    val = shuffled.iloc[test_size : test_size + val_size]
    train = shuffled.iloc[test_size + val_size :]
    if max_train:
        train = train.iloc[:max_train]
    return train, val, test


def to_records(df: pd.DataFrame, prefix: str) -> list[dict]:
    return [
        {"id": f"{prefix}-{i:05d}", "text": row["text"], "label": {f: row[f] for f in FIELDS}}
        for i, (_, row) in enumerate(df.iterrows())
    ]


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
