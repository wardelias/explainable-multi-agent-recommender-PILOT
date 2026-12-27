"""pilot.analysis32m on planted answers, and on the real 1M answers where the result is known."""

import argparse
import itertools
import json
import math

import numpy as np
import pytest

from pilot import config as C
from pilot import run32m
from pilot.experiment import load_sets
from pilot.tracking import RunStore

pytest.importorskip("statsmodels")
from pilot import analysis32m as A  # noqa: E402


def planted(sets, role="experiment", niche_works=True, seed=0):
    """Answers in which only the popularity sentence matters. Film order adds noise."""
    rng = np.random.default_rng(seed)
    taste = {i: rng.normal(size=20) for i in range(len(sets["sets"]))}
    records = []
    for condition, s, o, w in run32m.grid(sets, role):
        cset, spec = sets["sets"][s], run32m.CONDITIONS[condition]
        noise = np.random.default_rng([seed, s, o, ord(w)]).normal(size=20)
        popular = np.array([f["group"] == "popular" for f in cset["candidates"]], dtype=float)
        lean = 0.0 if not isinstance(spec, dict) or not niche_works else (-2.0 if spec["niche"] == "niche" else 2.0)
        ranking = np.argsort(-(taste[s] + 0.8 * noise + lean * popular), kind="stable")[:10]
        ids = [cset["candidates"][i]["movie_id"] for i in ranking]
        records.append({"run_id": run32m.run_id(condition, s, o, w), "condition": condition,
                        "levels": spec if isinstance(spec, dict) else None, "set_idx": s, "order_idx": o, "wording": w,
                        "order": run32m.make_request(condition, cset, s, o, w)["order"], "ranking": ids, "valid": True,
                        "key_trait": "niche", "n_attempts": 1, "seconds_total": 10.0, "hardware": "test"})
    return records


def test_a_planted_effect_is_found_and_the_placebo_is_not():
    sets = run32m.load_sets()
    out = A.analyse(planted(sets), sets)
    niche = out["effects"]["niche"]
    assert niche["mean"] > 0.1 and niche["ci"][0] > 0
    assert niche["p"] == 1 / 1024 and niche["p_holm"] == pytest.approx(4 / 1024)  # ten users agree
    for slot in ("narrow", "novelty", "colour"):  # these sentences change nothing at all
        assert out["effects"][slot]["mean"] == pytest.approx(0, abs=1e-12)
        assert out["effects"][slot]["shared_films"] == 10
    assert out["checks"]["niche"]["users_as_expected"] == 10
    assert out["popularity"]["little-known personas"] < out["popularity"]["no persona"] < out["popularity"]["well-known personas"]
    assert out["stated"]["agree"] == out["stated"]["lists"] == 960
    assert sum(out["joint"]["credit"].values()) == pytest.approx(1)
    assert "| Popularity | " in A.report(out, "t")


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


def test_the_trial_user_gets_descriptions_without_tests(tmp_path, monkeypatch):
    sets = run32m.load_sets()
    out = A.analyse(planted(sets, "dry_run"), sets)
    assert out["health"]["users"] == 1
    assert math.isnan(out["effects"]["niche"]["p"]) and math.isnan(out["checks"]["niche"]["ci"][0])
    text = A.report(out, "Trial")
    assert "no tests or intervals" in text and "nan" not in text.lower()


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


def test_sign_flip_matches_counting_by_hand():
    values = np.array([0.3, 0.1, 0.2, -0.05, 0.4, 0.02])
    hits = sum(np.mean([s * v for s, v in zip(signs, values)]) >= values.mean() - 1e-12
               for signs in itertools.product((1, -1), repeat=6))
    assert A.sign_flip_p(values) == hits / 64
    assert math.isnan(A.sign_flip_p(values[:4]))


def test_command_line_writes_both_reports(tmp_path):
    class FakeLLM:
        model_id, constrained, hardware = "fake", True, "stand-in"

        def generate(self, messages, schema=None, max_new_tokens=200):
            ids = schema["properties"]["ranking"]["items"]["enum"]
            text = json.dumps({"ranking": ids[len(messages[1]["content"]) % 9:][:10], "rationale": "x", "key_trait": "none"})
            return {"text": text, "prompt_tokens": 1, "output_tokens": 1, "seconds": 0.0, "constrained": True}

    for determinism in (False, True):
        run32m.run(argparse.Namespace(dry_run=True, determinism=determinism, limit=None, model="fake", out=tmp_path),
                   lambda model: FakeLLM())
    A.main(["--dry-run", "--out", str(tmp_path)])
    text = (tmp_path / "dry_run_summary.md").read_text(encoding="utf-8")
    assert "Repeating 18 calls gave the identical list 18 times" in text and "(stand-in)" in text
    json.loads((tmp_path / "dry_run_analysis.json").read_text(encoding="utf-8"))
