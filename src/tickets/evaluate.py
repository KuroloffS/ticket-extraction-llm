"""Evaluate one model on the test split, or compare all saved results.

Usage:
    # floor: always predict the most common label
    python -m tickets.evaluate --predictor majority --name majority
    # a large API model, prompted (the model to beat on cost)
    python -m tickets.evaluate --predictor openai --base-url $LLM_BASE_URL --model $LLM_MODEL \
        --api-key-env LLM_API_KEY --name api-large --price-in 0.10 --price-out 0.40 --limit 300
    # your fine-tuned GGUF served by llama.cpp:  llama-server -m model.gguf --jinja --port 8080
    python -m tickets.evaluate --predictor openai --base-url http://localhost:8080/v1 --model local \
        --name finetuned-gguf-q4
    # base or fine-tuned model with transformers on a GPU
    python -m tickets.evaluate --predictor hf --model unsloth/Llama-3.2-3B-Instruct --adapter outputs/lora --name finetuned
    # the comparison table for the README
    python -m tickets.evaluate --compare
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from tickets.data import read_jsonl
from tickets.metrics import score
from tickets.parsing import parse_output
from tickets.predict import Generation, HFPredictor, MajorityPredictor, OpenAICompatiblePredictor, Predictor
from tickets.prompts import build_messages


def run_evaluation(
    predictor: Predictor,
    records: list[dict],
    schema: dict,
    name: str,
    price_in: float = 0.0,
    price_out: float = 0.0,
    hourly_cost: float = 0.0,
    progress: bool = True,
) -> dict:
    """Score a predictor. Costs: API price per 1M tokens and/or hourly cost of your own hardware."""
    outputs, golds, latencies, input_tokens, output_tokens, failures, errors = [], [], [], [], [], [], 0
    for i, record in enumerate(records, start=1):
        try:
            generation = predictor.generate(build_messages(record["text"], schema))
        except Exception as error:  # one failed request must not kill a long run
            errors += 1
            generation = Generation(text="", latency_ms=0.0)
            if errors <= 3:
                print(f"  request failed: {error}", file=sys.stderr)
        parsed = parse_output(generation.text, schema)
        outputs.append(parsed)
        golds.append(record["label"])
        latencies.append(generation.latency_ms)
        input_tokens.append(generation.input_tokens)
        output_tokens.append(generation.output_tokens)
        if parsed.fields != record["label"] and len(failures) < 10:
            failures.append({"id": record["id"], "expected": record["label"], "output": generation.text[:300]})
        if progress and i % 50 == 0:
            print(f"  {i}/{len(records)}")

    n = max(len(records), 1)
    api_cost = (sum(input_tokens) * price_in + sum(output_tokens) * price_out) / 1e6
    compute_cost = hourly_cost * sum(latencies) / 3_600_000
    ordered = sorted(latencies)
    return {
        "name": name,
        "model": predictor.name,
        "metrics": score(outputs, golds),
        "latency_ms": {
            "p50": round(statistics.median(ordered), 1) if ordered else 0.0,
            "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 1) if ordered else 0.0,
        },
        "avg_tokens": {"input": round(sum(input_tokens) / n, 1), "output": round(sum(output_tokens) / n, 1)},
        "cost_per_1k_tickets_usd": round(1000 * (api_cost + compute_cost) / n, 4),
        "request_errors": errors,
        "sample_failures": failures,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }


def save_result(result: dict, out_dir: str | Path = "results") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['name']}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return path


def compare(results_dir: str | Path = "results") -> str:
    results = [json.loads(p.read_text()) for p in sorted(Path(results_dir).glob("*.json"))]
    results.sort(key=lambda r: r["metrics"]["field_macro_f1"], reverse=True)
    header = (
        "| Model | JSON valid | Exact match | Field macro-F1 | type | queue | priority | language "
        "| p50 latency | Cost / 1k tickets |"
    )
    lines = [header, "|" + " --- |" * 10]
    for r in results:
        m, f = r["metrics"], r["metrics"]["per_field"]
        lines.append(
            f"| {r['name']} | {m['json_valid_rate']:.0%} | {m['exact_match']:.0%} | {m['field_macro_f1']:.3f} "
            f"| {f['type']['macro_f1']:.2f} | {f['queue']['macro_f1']:.2f} | {f['priority']['macro_f1']:.2f} "
            f"| {f['language']['macro_f1']:.2f} | {r['latency_ms']['p50']:.0f} ms | ${r['cost_per_1k_tickets_usd']:.3f} |"
        )
    table = "\n".join(lines) + "\n"
    (Path(results_dir) / "comparison.md").write_text(table)
    return table


def main() -> None:
    try:  # read .env if python-dotenv is installed
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--predictor", choices=["openai", "hf", "majority"])
    parser.add_argument("--model", help="model name (API) or Hugging Face id / local path")
    parser.add_argument("--adapter", help="LoRA adapter path or Hub id (hf predictor)")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--base-url", default=None, help="defaults to $LLM_BASE_URL for the openai predictor")
    parser.add_argument("--api-key-env", default="LLM_API_KEY", help="environment variable holding the API key")
    parser.add_argument("--name", help="results file name, e.g. api-large or finetuned-3b")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens ($LLM_PRICE_INPUT_PER_M)")
    parser.add_argument(
        "--price-out", type=float, default=None, help="USD per 1M output tokens ($LLM_PRICE_OUTPUT_PER_M)"
    )
    parser.add_argument("--hourly-cost", type=float, default=0.0, help="USD per hour of your own GPU/CPU")
    parser.add_argument("--results", default="results")
    parser.add_argument("--compare", action="store_true", help="print the comparison table of saved results")
    args = parser.parse_args()

    if args.compare:
        print(compare(args.results))
        return
    if not args.predictor or not args.name:
        parser.error("--predictor and --name are required (or use --compare)")

    data_dir = Path(args.data)
    schema = json.loads((data_dir / "schema.json").read_text())
    records = read_jsonl(data_dir / f"{args.split}.jsonl")[: args.limit]

    if args.predictor == "majority":
        predictor = MajorityPredictor([r["label"] for r in read_jsonl(data_dir / "train.jsonl")])
    elif args.predictor == "openai":
        model = args.model or os.getenv("LLM_MODEL")
        if not model:
            parser.error("--model (or LLM_MODEL in .env) is required")
        predictor = OpenAICompatiblePredictor(
            model, args.base_url or os.getenv("LLM_BASE_URL"), os.getenv(args.api_key_env)
        )
    else:
        predictor = HFPredictor(args.model, args.adapter, args.load_in_4bit)

    price_in = args.price_in if args.price_in is not None else float(os.getenv("LLM_PRICE_INPUT_PER_M", "0") or 0)
    price_out = args.price_out if args.price_out is not None else float(os.getenv("LLM_PRICE_OUTPUT_PER_M", "0") or 0)
    if args.predictor != "openai" or args.base_url and "localhost" in args.base_url:
        price_in = price_out = 0.0  # your own model: no per-token price, use --hourly-cost instead
    result = run_evaluation(predictor, records, schema, args.name, price_in, price_out, args.hourly_cost)
    path = save_result(result, args.results)
    m = result["metrics"]
    print(
        f"{args.name}: JSON valid {m['json_valid_rate']:.1%}, exact match {m['exact_match']:.1%}, "
        f"field macro-F1 {m['field_macro_f1']:.3f}, p50 {result['latency_ms']['p50']:.0f} ms, "
        f"${result['cost_per_1k_tickets_usd']:.3f} per 1k tickets -> {path}"
    )


if __name__ == "__main__":
    main()
