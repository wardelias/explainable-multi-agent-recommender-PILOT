"""pilot.run32m on the saved 32M candidate lists, with a stand-in for the language model."""

import argparse
import json

import pytest

from pilot import run32m as R


class FakeLLM:
    model_id = "fake"
    constrained = True

    def generate(self, messages, schema=None, max_new_tokens=200):
        ids = schema["properties"]["ranking"]["items"]["enum"]
        text = json.dumps({"ranking": ids[:10], "rationale": "stand-in", "key_trait": "none"})
        return {"text": text, "prompt_tokens": 1, "output_tokens": 1, "seconds": 0.0, "constrained": True}


def args(out, **changes):
    values = dict(dry_run=False, determinism=False, limit=None, model="fake", out=out)
    return argparse.Namespace(**{**values, **changes})


def test_the_grid_matches_the_work_plan():
    sets = R.load_sets()
    assert len(R.CONDITIONS) == 18
    cells = list(R.grid(sets))
    assert len(cells) == len(set(cells)) == 1080
    assert {sets["sets"][c[1]]["role"] for c in cells} == {"experiment"}
    assert len(list(R.grid(sets, "dry_run"))) == 108


def test_only_the_persona_block_differs_inside_a_cell():
    cset = R.load_sets()["sets"][0]
    for wording in ("A", "B"):
        requests = [R.make_request(c, cset, 0, 1, wording) for c in R.CONDITIONS]
        assert len({tuple(r["order"]) for r in requests}) == 1
        prompts = [r["messages"][1]["content"] for r in requests]
        assert len(set(prompts)) == 18
        shared = [p for p in prompts[0].split("\n") if "favourite genres" in p or p.startswith("C")]
        assert len(shared) == 21
        for p in prompts:
            assert all(line in p.split("\n") for line in shared)
            assert '"C07"' not in p


@pytest.mark.parametrize("raw, tidy", [
    ("Hunt, The (Jagten) (2012)", "The Hunt (Jagten) (2012)"),
    ("Boot, Das (Boat, The) (1981)", "Das Boot (The Boat) (1981)"),
    ("Professional, The (a.k.a. Cleaner, The) (1994)", "The Professional (a.k.a. The Cleaner) (1994)"),
    ("Enfant, L' (Child, The) (2005)", "L'Enfant (The Child) (2005)"),
    ("Crouching Tiger, Hidden Dragon (Wo hu cang long) (2000)",
     "Crouching Tiger, Hidden Dragon (Wo hu cang long) (2000)"),
    ("The Matrix (1999)", "The Matrix (1999)"),
])
def test_titles(raw, tidy):
    assert R.tidy_title(raw) == tidy


def test_dry_run_resumes_and_repeats(tmp_path, capsys):
    R.run(args(tmp_path, dry_run=True, limit=20), lambda model: FakeLLM())
    R.run(args(tmp_path, dry_run=True), lambda model: FakeLLM())
    lines = (tmp_path / "dry_run.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 108
    assert not (tmp_path / "runs.jsonl").exists()

    def no_model(model):
        raise AssertionError("nothing should be left to run")

    R.run(args(tmp_path, dry_run=True), no_model)
    R.run(args(tmp_path, dry_run=True, determinism=True), lambda model: FakeLLM())
    assert "determinism: 18/18" in capsys.readouterr().out


def test_answers_to_a_different_prompt_are_rejected(tmp_path):
    R.run(args(tmp_path, limit=1), lambda model: FakeLLM())
    path = tmp_path / "runs.jsonl"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["prompt"] += " edited"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        R.run(args(tmp_path), lambda model: FakeLLM())


def test_a_second_model_is_refused(tmp_path):
    R.run(args(tmp_path, limit=1), lambda model: FakeLLM())
    with pytest.raises(SystemExit):
        R.run(args(tmp_path, model="other"), lambda model: FakeLLM())
