from tickets.metrics import score
from tickets.parsing import extract_json_object, parse_output

SCHEMA = {
    "type": ["incident", "request"],
    "queue": ["Billing", "IT Support"],
    "priority": ["low", "high"],
    "language": ["de", "en"],
}
GOLD = {"type": "incident", "queue": "IT Support", "priority": "high", "language": "en"}


def test_extract_json_from_fenced_and_chatty_output():
    text = 'Sure!\n```json\n{"type": "incident", "note": "has {braces}"}\n```'
    assert extract_json_object(text) == {"type": "incident", "note": "has {braces}"}
    assert extract_json_object("no json here") is None
    assert extract_json_object("{broken: json}") is None


def test_parse_output_canonicalises_case_and_rejects_unknown_values():
    parsed = parse_output('{"type": "Incident", "queue": "it support", "priority": "HIGH", "language": "en"}', SCHEMA)
    assert parsed.fields == GOLD and parsed.valid_schema
    unknown = parse_output('{"type": "incident", "queue": "Marketing", "priority": "high", "language": "en"}', SCHEMA)
    assert unknown.valid_json and not unknown.valid_schema
    assert unknown.fields["queue"] is None


def test_score_perfect_and_partial():
    perfect = parse_output('{"type": "incident", "queue": "IT Support", "priority": "high", "language": "en"}', SCHEMA)
    wrong_queue = parse_output('{"type": "incident", "queue": "Billing", "priority": "high", "language": "en"}', SCHEMA)
    garbage = parse_output("I think it's urgent", SCHEMA)

    assert score([perfect], [GOLD])["exact_match"] == 1.0
    result = score([perfect, wrong_queue, garbage], [GOLD, GOLD, GOLD])
    assert result["json_valid_rate"] == round(2 / 3, 4)
    assert result["exact_match"] == round(1 / 3, 4)
    assert result["per_field"]["type"]["accuracy"] == round(2 / 3, 4)
    assert result["per_field"]["queue"]["accuracy"] == round(1 / 3, 4)
