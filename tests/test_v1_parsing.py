import json

from pilot.v1.parsing import parse_output

CANDIDATES = set(range(100, 120))
GOOD_IDS = list(range(100, 110))


def answer(ids, reason="I like these."):
    return json.dumps({"top10": ids, "reason": reason})


def test_valid_answer():
    output, error = parse_output(answer(GOOD_IDS), CANDIDATES)
    assert error is None
    assert output.top10 == GOOD_IDS


def test_json_inside_code_fence_and_text():
    text = "Sure! Here it is:\n```json\n" + answer(GOOD_IDS) + "\n```"
    output, error = parse_output(text, CANDIDATES)
    assert error is None and output.top10 == GOOD_IDS


def test_rejects_non_json():
    assert parse_output("I would pick Alien and Gattaca.", CANDIDATES)[1] == "no JSON object found"
    assert parse_output('{"top10": [100, 101,', CANDIDATES)[1] == "no JSON object found"
    assert parse_output('{"top10": [100 101]}', CANDIDATES)[1].startswith("invalid JSON")


def test_rejects_wrong_schema():
    assert parse_output('{"movies": [1, 2]}', CANDIDATES)[1].startswith("wrong schema")


def test_rejects_wrong_length_duplicates_and_unknown_ids():
    assert parse_output(answer(GOOD_IDS[:9]), CANDIDATES)[1] == "expected 10 ids, got 9"
    assert parse_output(answer(GOOD_IDS[:9] + [100]), CANDIDATES)[1] == "duplicate ids"
    assert "not in the candidate list" in parse_output(answer(GOOD_IDS[:9] + [999]), CANDIDATES)[1]
