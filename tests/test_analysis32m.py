"""pilot.analysis32m on planted answers, and on the real 1M answers where the result is known."""

import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest

from pilot import config as C
from pilot import run32m
from pilot.experiment import load_sets
from pilot.metrics import mean_pop_pct, rbo
from pilot.tracking import RunStore

pytest.importorskip("statsmodels")
from pilot import analysis32m as A  # noqa: E402


def planted(sets, role="experiment", niche_works=True, seed=0, shuffles={}, narrow_needs_popular=0.0, novelty_works=0.0):
    """Answers in which only the popularity sentence matters. Film order adds noise.

    shuffles: how much each sentence moves the list without meaning anything, as the placebo did in the pilot.
    narrow_needs_popular: the genre sentence works, but only for personas that like well-known films.
    novelty_works: the third sentence brings films that are further from the user's history.
    """
    rng = np.random.default_rng(seed)
    taste = {i: rng.normal(size=20) for i in range(len(sets["sets"]))}
    records = []
    for condition, s, o, w in run32m.grid(sets, role):
        cset, spec = sets["sets"][s], run32m.CONDITIONS[condition]
        noise = np.random.default_rng([seed, s, o, ord(w)]).normal(size=20)
        popular = np.array([f["group"] == "popular" for f in cset["candidates"]], dtype=float)
        lean = 0.0 if not isinstance(spec, dict) or not niche_works else (-2.0 if spec["niche"] == "niche" else 2.0)
        score = taste[s] + 0.8 * noise + lean * popular
        for i, slot in enumerate(C.SLOTS if isinstance(spec, dict) else ()):
            if spec[slot] != C.REFERENCE[slot]:
                score += shuffles.get(slot, 0.0) * np.random.default_rng([seed, s, i]).normal(size=20)
        if isinstance(spec, dict) and spec["narrow"] == "narrow" and spec["niche"] == "mainstream":
            score += narrow_needs_popular * np.random.default_rng([seed, s, 99]).normal(size=20)
        if isinstance(spec, dict) and spec["novelty"] == "different":
            close = np.array([f["content_score"] for f in cset["candidates"]])
            score -= novelty_works * (close - close.mean()) / close.std()
        ranking = np.argsort(-score, kind="stable")[:10]
        ids = [cset["candidates"][i]["movie_id"] for i in ranking]
        records.append({"run_id": run32m.run_id(condition, s, o, w), "condition": condition,
                        "levels": spec if isinstance(spec, dict) else None, "set_idx": s, "order_idx": o, "wording": w,
                        "order": run32m.make_request(condition, cset, s, o, w)["order"], "ranking": ids, "valid": True,
                        "key_trait": "niche", "rationale": "short", "rationale_chars": 400, "n_attempts": 1,
                        "seconds_total": 10.0, "model_id": "stand-in", "hardware": "test"})
    return records


def every_sentence(strength):
    return dict.fromkeys(("narrow", "novelty", "colour"), strength)


def test_a_planted_effect_is_found_and_the_placebo_is_not():
    sets = run32m.load_sets()
    out = A.analyse(planted(sets), sets)
    niche = out["effects"]["niche"]
    assert niche["mean"] > 0.1 and niche["ci"][0] > 0
    assert niche["p"] == 1 / 1024 and niche["p_holm"] == pytest.approx(4 / 1024)  # ten users agree
    for slot in ("narrow", "novelty", "colour"):  # these sentences change nothing at all
        assert out["effects"][slot]["mean"] == pytest.approx(0, abs=1e-12)
        assert out["flip_means"][slot]["films_kept"] == 10
    assert {s: e["matters"] for s, e in out["over_placebo"].items()} == {
        "niche": "yes", "narrow": "not followed", "novelty": "not followed"}
    assert out["wordings"]["extra_distance"]["niche"]["A"] > 0.1 < out["wordings"]["extra_distance"]["niche"]["B"]
    assert out["wordings"]["same_persona"] > 0  # the planted noise differs between the wordings
    assert out["checks"]["niche"]["users_as_expected"] == 10
    assert out["popularity"]["little-known personas"] < out["popularity"]["no persona"] < out["popularity"]["well-known personas"]
    assert out["stated"]["agree"] == out["stated"]["lists"] == 960
    assert sum(out["joint"]["credit"].values()) == pytest.approx(1)
    # agents always say "niche" here and niche always is the mover: habit and truth cannot be told apart
    assert [passed for _, passed, _ in out["faithfulness"]] == [True, True, True, None, True]
    sizes = out["regression"]["niche"]
    assert sizes["niche"] > 0.5 and max(v for k, v in sizes.items() if k != "niche") < 0.01
    text = A.report(out, "t")
    assert "| Popularity | " in text and "nan" not in text.lower()
    assert "1,080 of 1,080 calls" in text and "not finished" not in text


def test_the_number_of_pairs_is_the_boards():
    sets = run32m.load_sets()
    out = A.analyse(planted(sets), sets)
    assert out["pairs"] == dict.fromkeys(C.SLOTS, 480) and out["planned"]["pairs"] == 480
    assert out["order_noise_pairs"] == out["planned"]["order_noise_pairs"] == 960
    table = A.readable(out["counterfactuals"], sets)
    assert len(table) == 4 * 480
    row = table.iloc[0]
    assert (row["persona"], row["flip"], row["from"], row["to"]) == ("mainstream-broad-similar-blue", "niche", "mainstream", "niche")


def test_a_sentence_that_moves_the_list_no_more_than_the_placebo_does_not_count():
    """The pilot's lesson: any changed sentence moves the list, so order noise alone is too easy to beat."""
    sets = run32m.load_sets()
    out = A.analyse(planted(sets, shuffles=every_sentence(0.3)), sets)
    assert out["effects"]["novelty"]["p_holm"] < 0.05 < out["over_placebo"]["novelty"]["p_holm"]
    assert out["over_placebo"]["novelty"]["matters"] != "yes" and out["over_placebo"]["niche"]["matters"] == "yes"


@pytest.mark.parametrize("novelty_works, shuffles, verdict", [
    (1.0, {"colour": 0.2}, "yes"),  # moves its own measure, beats the order noise and the placebo
    (0.5, {"colour": 1.0}, "no"),  # moves its own measure, but changing the colour moves the list more
    (0.0, {"novelty": 1.0, "colour": 0.2}, "not followed"),  # moves the list, but not further from the history
])
def test_when_a_sentence_matters(novelty_works, shuffles, verdict):
    sets = run32m.load_sets()
    out = A.analyse(planted(sets, novelty_works=novelty_works, shuffles=shuffles), sets)
    assert out["over_placebo"]["novelty"]["matters"] == verdict
    assert verdict in A.report(out, "t")


def test_an_interaction_is_found():
    sets = run32m.load_sets()
    out = A.analyse(planted(sets, narrow_needs_popular=1.5), sets)
    hidden = out["interactions"]["narrow|niche"]  # the genre sentence does nothing once niche is on
    assert hidden["ordinary"] > 0.1 and hidden["distinctive"] == pytest.approx(0, abs=1e-12)
    assert hidden["mean"] < 0 and hidden["p"] == 2 / 1024  # two-sided, all ten users agree
    assert hidden["p_holm"] == pytest.approx(6 * hidden["p"])  # the smallest of six p-values
    assert out["interactions"]["novelty|niche"]["mean"] == pytest.approx(0, abs=1e-12)


def test_stated_traits_pass_only_when_they_name_the_mover():
    sets = run32m.load_sets()
    records = planted(sets, niche_works=False, shuffles=every_sentence(1.0))
    lists = {(r["set_idx"], r["order_idx"], r["wording"], r["condition"]): r["ranking"] for r in records}

    def mover(r):
        gaps = {}
        for slot, level in r["levels"].items():
            other = next(v for v in C.ATTRIBUTES[slot] if v != level)
            name = "-".join({**r["levels"], slot: other}.values())
            gaps[slot] = 1 - rbo(r["ranking"], lists[r["set_idx"], r["order_idx"], r["wording"], name])
        return max(gaps, key=gaps.get) if any(gaps.values()) else "none"

    truth = [mover(r) if r["levels"] else "none" for r in records]
    shuffled = np.random.default_rng(1).permutation(truth).tolist()
    for traits, passed in ((truth, True), (shuffled, False)):
        for r, trait in zip(records, traits):
            r["key_trait"] = trait
        assert A.analyse(records, sets)["faithfulness"][3][1] is passed


def test_partial_eta_squared_by_hand():
    """In a complete factorial the sum of squares of a sentence is n/4 times its squared effect."""
    sets = run32m.load_sets()
    out = A.analyse(planted(sets), sets)
    films = [{f["movie_id"]: f for f in s["candidates"]} for s in sets["sets"]]
    rows = [(r["levels"], r["set_idx"], r["wording"], mean_pop_pct(r["ranking"], films[r["set_idx"]]))
            for r in planted(sets) if r["levels"]]
    y = np.array([v for *_, v in rows])
    signs = {s: np.array([1 if lv[s] == C.REFERENCE[s] else -1 for lv, *_ in rows]) for s in C.SLOTS}
    terms = [signs[s] for s in C.SLOTS] + [signs[a] * signs[b] for a, b in itertools.combinations(C.SLOTS, 2)]
    ss = [len(y) * np.mean(y * t) ** 2 for t in terms]
    users = np.array([u for _, u, _, _ in rows])
    rest = y - y.mean() - sum(np.mean(y * t) * t for t in terms)
    rest = rest - np.array([rest[users == u].mean() for u in users])
    words = np.array([w for *_, w, _ in rows])
    rest = rest - np.array([rest[words == w].mean() for w in words])
    assert out["regression"]["niche"]["niche"] == pytest.approx(ss[0] / (ss[0] + np.sum(rest ** 2)))
    assert out["regression"]["niche"]["niche:narrow"] == pytest.approx(ss[4] / (ss[4] + np.sum(rest ** 2)), abs=1e-9)


def test_no_effect_gives_no_finding():
    sets = run32m.load_sets()
    out = A.analyse(planted(sets, niche_works=False), sets)
    assert out["effects"]["niche"]["mean"] == pytest.approx(0, abs=1e-12)
    assert out["effects"]["niche"]["p_holm"] == 1


def test_missing_answers_are_skipped_not_filled():
    sets = run32m.load_sets()
    records = planted(sets)
    for r in records[::7]:
        r.update(valid=False, ranking=None)
    out = A.analyse(records, sets)
    assert out["health"]["valid"] == sum(r["valid"] for r in records) < 1080
    assert out["effects"]["niche"]["mean"] > 0.1


@pytest.mark.parametrize("n", [18, 20, 40, 60, 107])
def test_an_unfinished_trial_can_be_read(n):
    sets = run32m.load_sets()
    text = A.report(A.analyse(planted(sets, "dry_run")[:n], sets), "Trial")
    assert "nan" not in text.lower() and f"{n} of 108 calls" in text and "not finished" in text


def test_too_few_answers_are_refused():
    sets = run32m.load_sets()
    with pytest.raises(SystemExit, match="Not enough answers"):
        A.analyse(planted(sets)[:1], sets)


def test_the_trial_user_gets_descriptions_without_tests():
    sets = run32m.load_sets()
    out = A.analyse(planted(sets, "dry_run"), sets)
    assert out["health"]["users"] == 1 and out["planned"] == {"pairs": 48, "order_noise_pairs": 96}
    assert [passed for _, passed, _ in out["faithfulness"][:4]] == [None] * 4
    assert math.isnan(out["effects"]["niche"]["p"]) and math.isnan(out["checks"]["niche"]["ci"][0])
    text = A.report(out, "Trial")
    assert "One user only, so there are no tests or intervals" in text and "not finished" not in text and "nan" not in text.lower()


def test_same_effect_as_the_pilot_analysis_on_the_real_1m_answers():
    """On the Reference background the outcome must equal the saved pilot result."""
    for recommender, folder in (("als", "pilot_als"),):
        saved = json.loads((C.ROOT / "results" / folder / "analysis.json").read_text(encoding="utf-8"))
        lists: dict = {}
        for r in RunStore(C.results_dir(recommender) / "runs.jsonl", load_sets(recommender)).records():
            lists.setdefault((r["set_idx"], r["order_idx"], r["wording"]), {})[A.code_of(r)] = r["ranking"]
        for i, slot in enumerate(C.SLOTS):
            flipped = "".join("1" if j == i else "0" for j in range(4))
            per_user = A.user_means(lists, A.beyond_order(i, [("0000", flipped)]))
            assert per_user.mean() == pytest.approx(saved["h1"]["matched_tests"][slot]["separate"]["effect"])


def test_same_counterfactual_table_as_the_pilot_on_the_real_1m_answers():
    saved = json.loads((C.ROOT / "results" / "pilot_als" / "analysis.json").read_text(encoding="utf-8"))["counterfactual_table"]
    sets, lists = load_sets("als"), {}
    for r in RunStore(C.results_dir("als") / "runs.jsonl", sets).records():
        lists.setdefault((r["set_idx"], r["order_idx"], r["wording"]), {})[A.code_of(r)] = r["ranking"]
    table = A.counterfactuals(lists, [{f["movie_id"]: f for f in s["candidates"]} for s in sets["sets"]])
    table = table[table.code == "0000"]
    for slot, old in zip(C.SLOTS, saved):
        new = table[table.flip == slot][A.OUTCOMES].mean()
        assert len(table[table.flip == slot]) == 16
        for ours, theirs in (("distance", "1-RBO"), ("jaccard", "Jaccard"), ("change_niche", "popularity shift"),
                             ("change_narrow", "genre spread change"), ("change_novelty", "distance change")):
            assert new[ours] == pytest.approx(old[theirs])


def test_equivalence_needs_five_users_and_works_without_spread():
    assert A.equivalence_p(np.zeros(10)) == 0 and A.equivalence_p(np.full(10, 0.2)) == 1
    assert math.isnan(A.equivalence_p(np.array([0.01, 0.02, 0.0, 0.01])))
    small = np.array([0.01, -0.02, 0.03, 0.0, 0.01, 0.02])
    assert A.equivalence_p(small) < 0.05 < A.equivalence_p(small + 0.2)


def test_sign_flip_matches_counting_by_hand():
    values = np.array([0.3, 0.1, 0.2, -0.05, 0.4, 0.02])
    hits = sum(np.mean([s * v for s, v in zip(signs, values)]) >= values.mean() - 1e-12
               for signs in itertools.product((1, -1), repeat=6))
    assert A.sign_flip_p(values) == hits / 64
    assert math.isnan(A.sign_flip_p(values[:4]))


@pytest.mark.parametrize("ids, prefix, labels", [("numbers", "dry_run_", "C01 to C09"), ("letters", "dry_run_letters_", "A to I")])
def test_command_line_writes_the_report_and_the_table(tmp_path, ids, prefix, labels):
    class FakeLLM:
        model_id, constrained, hardware = "fake", True, "stand-in"

        def generate(self, messages, schema=None, max_new_tokens=200):
            ids = schema["properties"]["ranking"]["items"]["enum"]
            text = json.dumps({"ranking": ids[len(messages[1]["content"]) % 9:][:10], "rationale": "x", "key_trait": "none"})
            return {"text": text, "prompt_tokens": 1, "output_tokens": 1, "seconds": 0.0, "constrained": True}

    for extra in ([], ["--determinism"]):
        run32m.run(run32m.arguments(["--dry-run", "--ids", ids, "--model", "fake", "--out", str(tmp_path), "--no-mlflow", *extra]),
                   lambda model: FakeLLM())
    A.main(["--dry-run", "--ids", ids, "--out", str(tmp_path)])
    text = (tmp_path / f"{prefix}summary.md").read_text(encoding="utf-8")
    assert f"| 1 to 9 ({labels}) | 45% |" in text and f"First places by film ID: {labels.split()[0]} " in text
    assert "Repeating 18 calls gave the identical list 18 times" in text and "(stand-in)" in text
    json.loads((tmp_path / f"{prefix}analysis.json").read_text(encoding="utf-8"))
    table = pd.read_csv(tmp_path / f"{prefix}counterfactuals.csv")
    assert len(table) == 4 * 48 and set(table.user_id) == {129880} and not table.isna().any().any()
