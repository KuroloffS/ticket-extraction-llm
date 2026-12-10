"""Prepare the data: clean labels, split, write JSONL for evaluation and for fine-tuning.

Usage:
    python -m tickets.prepare --source hf                       # download from Hugging Face
    python -m tickets.prepare --source my_tickets.csv --top-queues 8

Writes to data/processed/:
    train.jsonl, val.jsonl, test.jsonl   {"id", "text", "label": {type, queue, priority, language}}
    sft_train.jsonl, sft_val.jsonl       prompt/completion chat format for TRL / Unsloth
    schema.json                          allowed values per field (also used in the prompt)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tickets import FIELDS
from tickets.data import build_schema, load_raw, normalize, split, to_records, write_jsonl
from tickets.prompts import sft_example


def prepare(
    source: str,
    out_dir: str | Path = "data/processed",
    top_queues: int = 10,
    max_train: int | None = 6000,
    val_size: int = 500,
    test_size: int = 1000,
    max_chars: int = 2000,
    seed: int = 42,
) -> dict:
    out_dir = Path(out_dir)
    df = normalize(load_raw(source), top_queues=top_queues, max_chars=max_chars)
    schema = build_schema(df)
    train, val, test = split(df, val_size=val_size, test_size=test_size, max_train=max_train, seed=seed)

    records = {"train": to_records(train, "train"), "val": to_records(val, "val"), "test": to_records(test, "test")}
    for name, rows in records.items():
        write_jsonl(rows, out_dir / f"{name}.jsonl")
    write_jsonl([sft_example(r, schema) for r in records["train"]], out_dir / "sft_train.jsonl")
    write_jsonl([sft_example(r, schema) for r in records["val"]], out_dir / "sft_val.jsonl")
    (out_dir / "schema.json").write_text(json.dumps(schema, indent=2, ensure_ascii=False))

    return {
        "rows": {name: len(rows) for name, rows in records.items()},
        "label_counts": {f: train[f].value_counts().to_dict() for f in FIELDS},
        "schema": schema,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--source", default="hf", help='"hf" or a local .csv/.jsonl/.parquet file')
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--top-queues", type=int, default=10)
    parser.add_argument("--max-train", type=int, default=6000, help="cap training rows to keep training short")
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = prepare(
        args.source, args.out, args.top_queues, args.max_train, args.val_size, args.test_size, args.max_chars, args.seed
    )
    print(json.dumps(stats["rows"]))
    for field, counts in stats["label_counts"].items():
        print(f"{field}: {counts}")
    print(f"Wrote files to {args.out}")


if __name__ == "__main__":
    main()
