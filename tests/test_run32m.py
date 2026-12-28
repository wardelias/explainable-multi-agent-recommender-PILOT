"""pilot.run32m on the saved 32M candidate lists, with a stand-in for the language model."""

import argparse
import json
import sys
from types import SimpleNamespace

import pytest

from pilot import config as C
from pilot import run32m as R


class FakeLLM:
    constrained = True

    def __init__(self, model_id="fake"):
        self.model_id, self.asked = model_id, []

    def generate(self, messages, schema=None, max_new_tokens=200):
        self.asked.append((schema["properties"]["rationale"]["maxLength"], max_new_tokens))
        ids = schema["properties"]["ranking"]["items"]["enum"]
        text = json.dumps({"ranking": ids[:10], "rationale": "stand-in", "key_trait": "none"})
        return {"text": text, "prompt_tokens": 1, "output_tokens": 1, "seconds": 0.0, "constrained": True}


def args(out, **changes):
    values = vars(R.arguments(["--model", "fake", "--out", str(out), "--no-mlflow"]))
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


def test_the_trial_asks_the_4b_model_and_the_experiment_the_9b(tmp_path):
    asked = []
    for dry_run in (True, False):
        R.run(args(tmp_path, dry_run=dry_run, model=None, limit=1), lambda model: asked.append(model) or FakeLLM(model))
    assert asked == ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"]


def test_the_9b_model_is_not_started_on_one_small_gpu(monkeypatch):
    def gpus(n):
        return SimpleNamespace(cuda=SimpleNamespace(
            device_count=lambda: n, get_device_properties=lambda i: SimpleNamespace(total_memory=16.1e9)))

    monkeypatch.setitem(sys.modules, "pilot.llm", SimpleNamespace(LocalLLM=lambda model: f"loaded {model}"))
    monkeypatch.setitem(sys.modules, "torch", gpus(1))
    assert R.load_model(C.MODEL_ID) == f"loaded {C.MODEL_ID}"
    with pytest.raises(SystemExit, match="T4 x2"):
        R.load_model(C.FINAL_MODEL_ID)
    monkeypatch.setitem(sys.modules, "torch", gpus(2))
    assert R.load_model(C.FINAL_MODEL_ID) == f"loaded {C.FINAL_MODEL_ID}"


def test_agents_may_write_a_longer_rationale_than_in_the_pilot(tmp_path):
    from pilot.agent import rank

    llm = FakeLLM()
    R.run(args(tmp_path, limit=1), lambda model: llm)
    rank(llm, [{"role": "user", "content": "x"}], [f"C{i:02d}" for i in range(1, 21)])
    assert llm.asked == [(400, 300), (200, 200)]  # the saved 1M answers were made with 200
    record = json.loads((tmp_path / "runs.jsonl").read_text(encoding="utf-8"))
    assert record["rationale_chars"] == 400 and record["max_new_tokens"] == 300


def test_a_time_limit_stops_cleanly_and_the_next_run_continues(tmp_path, capsys):
    R.run(args(tmp_path, dry_run=True, hours=1e-12), lambda model: FakeLLM())
    assert "107 calls left" in capsys.readouterr().out
    R.run(args(tmp_path, dry_run=True, hours=5), lambda model: FakeLLM())
    out = capsys.readouterr().out
    assert "1 of 108 already done, 107 to run" in out and "calls left" not in out


def test_answers_from_before_the_longer_rationale_still_count(tmp_path):
    """A trial started with the first version of this runner has no rationale settings in its records."""
    R.run(args(tmp_path, dry_run=True, limit=3), lambda model: FakeLLM())
    path = tmp_path / "dry_run.jsonl"
    old = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(json.dumps({k: v for k, v in r.items() if k not in ("rationale_chars", "max_new_tokens")}) + "\n"
                            for r in old), encoding="utf-8")
    R.run(args(tmp_path, dry_run=True), lambda model: FakeLLM())
    assert len(path.read_text(encoding="utf-8").splitlines()) == 108


def test_four_rotated_orders_need_two_changed_lines(tmp_path, monkeypatch):
    """The board's other proposal: every film then visits each quarter of the list once."""
    monkeypatch.setattr(R, "N_ORDERS", 4)
    monkeypatch.setattr(R, "TAGS", {**R.TAGS, "order_strategy": "cyclic_v2", "n_orders": 4})
    sets = R.load_sets()
    assert len(list(R.grid(sets))) == 1440
    for set_idx, cset in enumerate(sets["sets"]):
        orders = [R.make_request("neutral", cset, set_idx, o, "A")["order"] for o in range(4)]
        assert all({order.index(film["movie_id"]) // 5 for order in orders} == {0, 1, 2, 3} for film in cset["candidates"])
    R.run(args(tmp_path, dry_run=True), lambda model: FakeLLM())
    assert len((tmp_path / "dry_run.jsonl").read_text(encoding="utf-8").splitlines()) == 144


def test_letter_ids_change_the_labels_and_nothing_else():
    sets = R.load_sets()
    for wording in C.WORDINGS:
        numbers, letters = (R.make_request("neutral", sets["sets"][0], 0, 1, wording, ids) for ids in ("numbers", "letters"))
        assert letters["ids"] == list("ABCDEFGHIJKLMNOPQRST") and letters["order"] == numbers["order"]
        assert [letters["id_to_movie"][x] for x in letters["ids"]] == letters["order"]
        text = letters["messages"][1]["content"]
        for number, letter in zip(numbers["ids"], letters["ids"]):
            text = text.replace(f"\n{letter}. ", f"\n{number}. ")
        assert text == numbers["messages"][1]["content"] != letters["messages"][1]["content"]


def test_the_two_trials_are_kept_apart(tmp_path):
    sets = R.load_sets()
    for ids in ("numbers", "letters"):
        R.run(args(tmp_path, dry_run=True, ids=ids), lambda model: FakeLLM())
        R.run(args(tmp_path, dry_run=True, ids=ids, determinism=True), lambda model: FakeLLM())
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "dry_run.jsonl", "dry_run_determinism.jsonl", "dry_run_letters.jsonl", "dry_run_letters_determinism.jsonl"]
    numbers, letters = (R.Store(R.answers_file(tmp_path, True, ids), sets, ids).records() for ids in ("numbers", "letters"))
    assert [r["run_id"] + "-letters" for r in numbers] == [r["run_id"] for r in letters] and len(letters) == 108
    assert [r["order"] for r in numbers] == [r["order"] for r in letters]
    assert {r["prompt_version"] for r in letters} == {"v4_letters"} and letters[0]["ranking_ids"] == list("ABCDEFGHIJ")
    for ids, other in (("numbers", "letters"), ("letters", "numbers")):
        with pytest.raises(ValueError):
            R.Store(R.answers_file(tmp_path, True, ids), sets, other).records()


def test_mirrored_lists_are_the_same_lists_upside_down(tmp_path):
    sets = R.load_sets()
    options = dict(dry_run=True, ids="letters")
    R.run(args(tmp_path, **options), lambda model: FakeLLM())
    R.run(args(tmp_path, **options, mirrored=True, limit=20), lambda model: FakeLLM())
    R.run(args(tmp_path, **options, mirrored=True), lambda model: FakeLLM())
    R.run(args(tmp_path, **options, mirrored=True), lambda model: pytest.fail("nothing should be left to run"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dry_run_letters.jsonl", "dry_run_letters_mirrored.jsonl"]
    upright, turned = (R.Store(R.answers_file(tmp_path, True, "letters", check), sets, "letters", check == "mirrored").records()
                       for check in ("", "mirrored"))
    partners = [r for r in upright if r["wording"] == "A"]
    assert len(upright) == 108 and len(turned) == len(partners) == 54
    for r, partner in zip(turned, partners):
        assert r["run_id"] == partner["run_id"] + "-mirrored" and r["order"] == partner["order"][::-1]
        lines, partner_lines = ([line[3:] for line in x["prompt"].split("\n") if line[1:3] == ". " and line[0].isupper()] for x in (r, partner))
        assert len(lines) == 20 and lines == partner_lines[::-1]
        assert r["ranking"] == r["order"][:10]  # the answer is read with the labels of the turned list
    assert {r["order_strategy"] for r in turned} == {"random_v1_mirrored"} and {r["order_strategy"] for r in upright} == {"random_v1"}
    for check, mirrored in (("", True), ("mirrored", False)):  # neither file is accepted as the other
        with pytest.raises(ValueError):
            R.Store(R.answers_file(tmp_path, True, "letters", check), sets, "letters", mirrored).records()


def test_one_check_at_a_time():
    with pytest.raises(SystemExit):
        R.arguments(["--dry-run", "--determinism", "--mirrored"])
