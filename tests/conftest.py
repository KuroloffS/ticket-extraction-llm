"""Synthetic tickets with the same columns as the real dataset, so tests run offline."""

from __future__ import annotations

import json
import random

import pandas as pd
import pytest

from tickets.prepare import prepare

TYPES = ["Incident", "Request", "Problem", "Change"]
QUEUES = [
    "Technical Support",
    "Billing and Payments",
    "Product Support",
    "IT Support",
    "Customer Service",
    "Returns and Exchanges",
    "Sales and Pre-Sales",
    "Human Resources",
    "Service Outages and Maintenance",
    "General Inquiry",
    "Rare Queue A",
    "Rare Queue B",
]
PRIORITIES = ["low", "medium", "high"]


def synthetic_tickets(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        queue = rng.choice(QUEUES[:10]) if rng.random() > 0.03 else rng.choice(QUEUES[10:])
        priority = rng.choice(PRIORITIES)
        language = rng.choice(["en", "de"])
        kind = rng.choice(TYPES)
        greeting = "Hello team" if language == "en" else "Hallo Team"
        rows.append(
            {
                "subject": f"{kind} about {queue} #{i}" if rng.random() > 0.1 else None,
                "body": f"{greeting}, this is a {priority} priority {kind.lower()} for {queue}. Ticket number {i}.",
                "answer": "Thanks, we are on it.",
                "type": kind,
                "queue": queue,
                "priority": priority.upper() if i % 7 == 0 else priority,
                "language": language,
                "version": 1,
                "tag_1": "Tag",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def processed_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("tickets")
    csv = root / "tickets.csv"
    synthetic_tickets().to_csv(csv, index=False)
    prepare(str(csv), root / "processed", top_queues=10, max_train=400, val_size=50, test_size=100)
    return root / "processed"


@pytest.fixture(scope="session")
def schema(processed_dir) -> dict:
    return json.loads((processed_dir / "schema.json").read_text())
