"""pilot.run32m on the saved 32M candidate lists, with a stand-in for the language model."""

import argparse
import itertools
import json
import re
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
    values = vars(R.arguments(["experiment", "--model", "fake", "--out", str(out), "--no-mlflow"]))
    return argparse.Namespace(**{**values, **changes})


def no_model(model):
    raise AssertionError("nothing should be left to run")


def test_the_grid_matches_the_work_plan():
    sets = R.load_sets()
    assert len(R.CONDITIONS) == 18
    cells = list(R.grid(sets))
    assert len(cells) == len(set(cells)) == 18 * 10 * 4 * 2
    assert {sets["sets"][c[1]]["role"] for c in cells} == {"experiment"}
    assert [len(list(R.grid(sets, run))) for run in R.RUNS] == [108, 108, 144, 144, 144, 144, 1440]
    assert R.RUNS["trial3"][1:] == R.RUNS["experiment"][1:]  # until trial 4 decides about the question


def test_every_film_visits_each_quarter_of_the_list_once():
    sets = R.load_sets()
    for set_idx, cset in enumerate(sets["sets"]):
        orders = [R.make_request("neutral", cset, set_idx, o, "A")["order"] for o in range(4)]
        assert all({order.index(film["movie_id"]) // 5 for order in orders} == {0, 1, 2, 3} for film in cset["candidates"])
        # the first order is the one of the first trials, so 36 questions of the last trial were asked before
        assert orders[0] == R.make_request("neutral", cset, set_idx, 0, "A", "trial1")["order"]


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


def test_a_trial_resumes_and_repeats(tmp_path, capsys):
    R.run(args(tmp_path / "new", run="trial3", limit=20), lambda model: FakeLLM())
    R.run(args(tmp_path / "new", run="trial3"), lambda model: FakeLLM())
    assert len((tmp_path / "new" / "trial3.jsonl").read_text(encoding="utf-8").splitlines()) == 144
    R.run(args(tmp_path / "new", run="trial3"), no_model)
    R.run(args(tmp_path / "new", run="trial3", determinism=True), lambda model: FakeLLM())
    R.run(args(tmp_path / "new", run="trial3", determinism=True), no_model)
    assert "determinism: 18/18" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "new").iterdir()) == ["trial3.jsonl", "trial3_determinism.jsonl"]


def test_answers_to_a_different_prompt_are_rejected(tmp_path):
    R.run(args(tmp_path, limit=1), lambda model: FakeLLM())
    path = tmp_path / "experiment.jsonl"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["prompt"] += " edited"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        R.run(args(tmp_path), lambda model: FakeLLM())


def test_a_second_model_is_refused(tmp_path):
    R.run(args(tmp_path, limit=1), lambda model: FakeLLM())
    with pytest.raises(SystemExit):
        R.run(args(tmp_path, model="other"), lambda model: FakeLLM())


def test_the_first_trials_ask_the_4b_model_and_the_rest_the_9b(tmp_path, capsys):
    asked = []
    for run in R.RUNS:
        R.run(args(tmp_path, run=run, model=None, limit=1), lambda model: asked.append(model) or FakeLLM(model))
    assert asked == ["Qwen/Qwen3.5-4B"] * 2 + ["Qwen/Qwen3.5-9B"] * 5
    assert capsys.readouterr().out.count("hours for the 1,440 calls of the experiment") == 5  # the 9B's speed tells


def test_the_9b_model_is_not_started_on_one_small_gpu(monkeypatch):
    def gpus(n):
        return SimpleNamespace(cuda=SimpleNamespace(
            device_count=lambda: n, get_device_properties=lambda i: SimpleNamespace(total_memory=16.1e9)))

    monkeypatch.setitem(sys.modules, "pilot.llm", SimpleNamespace(LocalLLM=lambda model, dtype: f"loaded {model} in {dtype}"))
    monkeypatch.setitem(sys.modules, "torch", gpus(1))
    assert R.load_model(C.MODEL_ID) == f"loaded {C.MODEL_ID} in bfloat16"
    with pytest.raises(SystemExit, match="T4 x2"):
        R.load_model(C.FINAL_MODEL_ID)
    monkeypatch.setitem(sys.modules, "torch", gpus(2))
    assert R.load_model(C.FINAL_MODEL_ID, "float16") == f"loaded {C.FINAL_MODEL_ID} in float16"


def test_agents_may_write_a_longer_rationale_than_in_the_pilot(tmp_path):
    from pilot.agent import rank

    llm = FakeLLM()
    R.run(args(tmp_path, limit=1), lambda model: llm)
    rank(llm, [{"role": "user", "content": "x"}], [f"C{i:02d}" for i in range(1, 21)])
    assert llm.asked == [(400, 300), (200, 200)]  # the saved 1M answers were made with 200
    record = json.loads((tmp_path / "experiment.jsonl").read_text(encoding="utf-8"))
    assert record["rationale_chars"] == 400 and record["max_new_tokens"] == 300


def test_a_time_limit_stops_cleanly_and_the_next_run_continues(tmp_path, capsys):
    R.run(args(tmp_path, run="trial3", hours=1e-12), lambda model: FakeLLM())
    assert "143 calls left" in capsys.readouterr().out
    R.run(args(tmp_path, run="trial3", hours=5), lambda model: FakeLLM())
    out = capsys.readouterr().out
    assert "1 of 144 already done, 143 to run" in out and "calls left" not in out


def test_letter_ids_change_the_labels_and_nothing_else():
    sets = R.load_sets()
    for wording in C.WORDINGS:
        numbers, letters = (R.make_request("neutral", sets["sets"][10], 10, 1, wording, run) for run in ("trial1", "trial2"))
        assert letters["ids"] == list("ABCDEFGHIJKLMNOPQRST") and letters["order"] == numbers["order"]
        assert [letters["id_to_movie"][x] for x in letters["ids"]] == letters["order"]
        text = letters["messages"][1]["content"]
        for number, letter in zip(numbers["ids"], letters["ids"]):
            text = text.replace(f"\n{letter}. ", f"\n{number}. ")
        assert text == numbers["messages"][1]["content"] != letters["messages"][1]["content"]


def test_trial_4_changes_only_the_lines_it_tests():
    sets = R.load_sets()
    cset, films = sets["sets"][10], {c["movie_id"]: c for c in sets["sets"][10]["candidates"]}
    for wording in C.WORDINGS:
        plain, ratings, no_genres, both = (R.make_request("neutral", cset, 10, 1, wording, run) for run in
                                           ("trial3", "trial4_ratings", "trial4_no_genres", "trial4_both"))
        assert plain["order"] == ratings["order"] == no_genres["order"] == both["order"]
        text, shown, without, neither = (r["messages"][1]["content"] for r in (plain, ratings, no_genres, both))
        rated = re.findall(r" \| rated by ([\d,]+) viewers\n", shown)
        assert [int(n.replace(",", "")) for n in rated] == [films[m]["n_ratings"] for m in ratings["order"]]
        assert re.sub(r" \| rated by [\d,]+ viewers", "", shown) == text
        genres = next(line for line in text.split("\n") if "favourite genres" in line)
        assert text.replace(f"\n{genres}\n", "") == without and "favourite genres" not in without
        assert re.sub(r" \| rated by [\d,]+ viewers", "", neither) == without


def test_one_run_is_not_accepted_as_another(tmp_path):
    """Trials 1 and 3 even share a third of their questions."""
    sets = R.load_sets()
    trials = [run for run in R.RUNS if run != "experiment"]
    for run in trials:
        R.run(args(tmp_path, run=run, limit=18), lambda model: FakeLLM())
        assert len(R.Store(tmp_path, run, sets).records()) == 18
    for run, other in itertools.permutations(trials, 2):
        (tmp_path / "copy").mkdir(exist_ok=True)
        (tmp_path / "copy" / f"{other}.jsonl").write_bytes((tmp_path / f"{run}.jsonl").read_bytes())
        with pytest.raises(ValueError):
            R.Store(tmp_path / "copy", other, sets).records()


def test_the_fp16_check_asks_the_same_18_questions(tmp_path, capsys):
    formats = []

    def load(model, dtype="bfloat16"):
        formats.append(dtype)
        return FakeLLM()

    with pytest.raises(SystemExit, match="Finish the first 18 calls"):
        R.run(args(tmp_path, run="trial3", float16=True), load)
    for extra in ({}, {"determinism": True}, {"float16": True}):
        R.run(args(tmp_path, run="trial3", **extra), load)
    assert formats == ["bfloat16", "bfloat16", "float16"] and "float16: 18/18 repeated calls" in capsys.readouterr().out
    sets = R.load_sets()
    again, fp16 = ([r["run_id"] for r in R.Store(tmp_path, "trial3", sets, repeat).records()] for repeat in R.REPEATS)
    assert again == fp16 and len(fp16) == 18
    with pytest.raises(SystemExit):
        R.arguments(["trial3", "--determinism", "--float16"])


def test_two_invalid_answers_do_not_count_as_the_same_list(tmp_path, capsys):
    class Broken(FakeLLM):
        def generate(self, messages, schema=None, max_new_tokens=200):
            return {**super().generate(messages, schema), "text": "{"}

    for extra in ({"limit": 18}, {"determinism": True}):
        R.run(args(tmp_path, run="trial3", **extra), lambda model: Broken())
    assert "determinism: 0/18 repeated calls" in capsys.readouterr().out


@pytest.mark.parametrize("run, calls", [("trial1", 108), ("trial2", 108), ("trial3", 144)])
def test_the_saved_trials_still_match_the_prompts(run, calls):
    sets = R.load_sets()
    records, repeats = (R.Store(R.RESULTS_DIR, run, sets, repeat).records() for repeat in ("", "determinism"))
    assert len(records) == calls and all(r["valid"] for r in records)
    first = {r["run_id"]: r["ranking"] for r in records}
    assert len(repeats) == 18 and all(r["ranking"] == first[r["run_id"]] for r in repeats)
