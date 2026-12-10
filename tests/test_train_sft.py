"""Smoke test of the TRL + PEFT training script on CPU with a tiny random model.

It checks the plumbing (data format, chat template, LoRA, saving, loading the adapter),
not model quality. Skipped when the training libraries are not installed.
"""

import pytest

pytest.importorskip("trl")
pytest.importorskip("peft")
torch = pytest.importorskip("torch")

from tickets.data import read_jsonl  # noqa: E402
from tickets.predict import HFPredictor  # noqa: E402
from tickets.prompts import build_messages  # noqa: E402
from tickets.train_sft import train  # noqa: E402

CHAT_TEMPLATE = (
    "{% for m in messages %}<s>{{ m['role'] }}\n{{ m['content'] }}</s>{% endfor %}"
    "{% if add_generation_prompt %}<s>assistant\n{% endif %}"
)


def make_tiny_model(path, texts):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        texts, trainers.BpeTrainer(vocab_size=800, special_tokens=["<unk>", "<s>", "</s>", "<pad>"])
    )
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>"
    )
    hf_tokenizer.chat_template = CHAT_TEMPLATE
    config = LlamaConfig(
        vocab_size=len(hf_tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=2048,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(path)
    hf_tokenizer.save_pretrained(path)


def test_lora_training_runs_and_adapter_loads(processed_dir, schema, tmp_path):
    rows = read_jsonl(processed_dir / "train.jsonl")
    texts = [build_messages(r["text"], schema)[0]["content"] + r["text"] for r in rows[:200]]
    model_dir = tmp_path / "tiny-llama"
    make_tiny_model(model_dir, texts)

    adapter = train(
        str(model_dir), processed_dir, tmp_path / "lora", max_steps=2, batch_size=2, grad_accum=1, max_length=1024
    )
    assert (adapter / "adapter_config.json").exists()

    predictor = HFPredictor(str(model_dir), adapter=str(adapter), max_new_tokens=8)
    generation = predictor.generate(build_messages("Printer is broken", schema))
    assert isinstance(generation.text, str) and generation.output_tokens <= 8
