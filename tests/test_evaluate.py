import json
from types import SimpleNamespace

from tickets.data import read_jsonl
from tickets.evaluate import compare, run_evaluation, save_result
from tickets.predict import MajorityPredictor, OpenAICompatiblePredictor
from tickets.prompts import target_json


class FakeOpenAIClient:
    """Mimics client.chat.completions.create for an 'oracle' that copies the gold label."""

    def __init__(self, records):
        self.answers = {r["text"]: target_json(r["label"]) for r in records}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, temperature, max_tokens):
        text = self.answers.get(messages[-1]["content"], "nonsense")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"```json\n{text}\n```"))],
            usage=SimpleNamespace(prompt_tokens=300, completion_tokens=30),
        )


def test_majority_baseline(processed_dir, schema, tmp_path):
    train = read_jsonl(processed_dir / "train.jsonl")
    test = read_jsonl(processed_dir / "test.jsonl")
    result = run_evaluation(MajorityPredictor([r["label"] for r in train]), test, schema, "majority", progress=False)
    assert result["metrics"]["json_valid_rate"] == 1.0
    assert result["metrics"]["exact_match"] < 0.2
    save_result(result, tmp_path)
    assert json.loads((tmp_path / "majority.json").read_text())["name"] == "majority"


def test_openai_compatible_predictor_and_costs(processed_dir, schema, tmp_path):
    test = read_jsonl(processed_dir / "test.jsonl")
    predictor = OpenAICompatiblePredictor("fake-model", client=FakeOpenAIClient(test))
    result = run_evaluation(predictor, test, schema, "oracle", price_in=0.10, price_out=0.40, progress=False)
    assert result["metrics"]["exact_match"] == 1.0
    assert result["metrics"]["field_macro_f1"] == 1.0
    # (300 * 0.10 + 30 * 0.40) / 1e6 per ticket -> $0.042 per 1,000 tickets
    assert result["cost_per_1k_tickets_usd"] == 0.042
    save_result(result, tmp_path)

    train = read_jsonl(processed_dir / "train.jsonl")
    save_result(
        run_evaluation(MajorityPredictor([r["label"] for r in train]), test, schema, "majority", progress=False),
        tmp_path,
    )
    table = compare(tmp_path)
    assert table.index("| oracle |") < table.index("| majority |")  # sorted by F1
    assert (tmp_path / "comparison.md").exists()


def test_failed_requests_are_counted_not_fatal(processed_dir, schema):
    class Broken:
        name = "broken"

        def generate(self, messages):
            raise TimeoutError("server down")

    result = run_evaluation(Broken(), read_jsonl(processed_dir / "test.jsonl")[:5], schema, "broken", progress=False)
    assert result["request_errors"] == 5
    assert result["metrics"]["json_valid_rate"] == 0.0
