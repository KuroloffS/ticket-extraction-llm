from tickets import FIELDS
from tickets.data import normalize, read_jsonl
from tickets.prompts import build_messages, sft_example, target_json

from .conftest import synthetic_tickets


def test_normalize_cleans_labels_and_merges_rare_queues():
    df = normalize(synthetic_tickets(), top_queues=10)
    assert set(df["priority"]) == {"low", "medium", "high"}  # "HIGH" -> "high"
    assert set(df["type"]) == {"incident", "request", "problem", "change"}
    assert "Other" in set(df["queue"]) and "Rare Queue A" not in set(df["queue"])
    assert df["text"].str.startswith("Subject:").any()


def test_prepare_writes_all_files(processed_dir, schema):
    for name in ("train", "val", "test", "sft_train", "sft_val"):
        assert (processed_dir / f"{name}.jsonl").exists()
    assert len(read_jsonl(processed_dir / "test.jsonl")) == 100
    assert len(read_jsonl(processed_dir / "val.jsonl")) == 50
    assert set(schema) == set(FIELDS)
    test_ids = {r["text"] for r in read_jsonl(processed_dir / "test.jsonl")}
    train_ids = {r["text"] for r in read_jsonl(processed_dir / "train.jsonl")}
    assert not test_ids & train_ids  # no leakage


def test_prompt_and_training_example(schema):
    record = {
        "id": "x",
        "text": "My invoice is wrong",
        "label": {"type": "problem", "queue": "Billing and Payments", "priority": "high", "language": "en"},
    }
    messages = build_messages(record["text"], schema)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "Billing and Payments" in messages[0]["content"]
    example = sft_example(record, schema)
    assert example["completion"] == [{"role": "assistant", "content": target_json(record["label"])}]
    assert target_json(record["label"]).startswith('{"type": "problem", "queue"')
