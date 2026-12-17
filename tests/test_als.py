"""ALS integration checks. Only the last test needs MovieLens and MiniLM."""

import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pilot import config as C
from pilot import run
from pilot.agent import make_request
from pilot.als import fit_scores, positive_matrix
from pilot.compare_candidates import compare
from pilot.data import build_candidate_set, load_ratings, prepare, stratified_pick
from pilot.experiment import fingerprint, load_sets, save_sets, validate_sets
from pilot.explain import explain_cell
from pilot.metrics import dist_from_history
from pilot.tracking import RunStore


def small_ratings():
    return pd.DataFrame(
        [(73, 409, 4), (73, 101, 1), (73, 409, 5), (4, 101, 5), (6, 999, 3),
         (5, 101, 4), (5, 409, 4)],
        columns=["user_id", "movie_id", "rating"],
    )


def test_sparse_matrix_maps_ids_and_counts_each_positive_pair_once():
    matrix, users, movies = positive_matrix(small_ratings())
    assert list(users) == [4, 5, 73]
    assert list(movies) == [101, 409]
    assert matrix.shape == (3, 2) and matrix.nnz == 4
    assert matrix[2, 0] == 0 and matrix[2, 1] == C.ALS_CONFIDENCE


def test_seeded_als_scores_map_back_to_users_and_films():
    scores, metadata = fit_scores(small_ratings(), [73, 4])
    repeat, _ = fit_scores(small_ratings(), [4, 73])
    assert metadata["positive_pairs"] == 4
    for user in scores:
        pd.testing.assert_series_equal(scores[user], repeat[user])
        assert scores[user].index.tolist() == [101, 409]
        assert np.isfinite(scores[user]).all()
    assert scores[73][409] > scores[73][101]
    assert scores[4][101] > scores[4][409]


def test_no_silent_fallback_to_content():
    with pytest.raises(ValueError, match="positive training ratings"):
        fit_scores(small_ratings(), [6])
    with pytest.raises(ValueError, match="positive rating"):
        fit_scores(small_ratings().assign(rating=2), [4])
    with pytest.raises(ValueError, match="eligible films"):
        stratified_pick(pd.DataFrame({"content_score": [0.1]}), 2, 3, np.random.default_rng(7))


def test_candidate_selection_uses_als_bands_and_excludes_all_seen_or_unscored():
    mids = pd.Index(range(1, 49), name="movie_id")
    movies = pd.DataFrame({
        "title": [f"Film {m}" for m in mids], "genres": [["Drama"]] * len(mids),
        "n_ratings": [800] * 28 + [30] * 20, "pop_pct": [96] * 28 + [30] * 20,
    }, index=mids)
    ratings = pd.DataFrame({"user_id": [7] * 6, "movie_id": range(1, 7),
                            "rating": [5] * 5 + [1], "timestamp": range(6)})
    movies.loc[8, "n_ratings"] = 1
    scores = pd.Series(-mids.to_numpy(), index=mids).drop(7).sort_index(ascending=False)
    emb = np.ones((len(mids), 1))
    group = build_candidate_set(ratings, movies, emb, 7, 7, scores)
    ids = [f["movie_id"] for f in group["candidates"]]
    assert len(set(ids)) == 20 and ids == sorted(ids)
    assert all(x >= 9 for x in ids)
    assert [(m - 9) // 2 for m in ids] == list(range(20))
    assert all(f["als_score"] == -f["movie_id"] for f in group["candidates"])


def test_als_breaks_borda_ties_but_never_changes_history_distance():
    films = {1: {"content_score": 0.8, "als_score": 0.1, "pop_pct": 99},
             2: {"content_score": 0.2, "als_score": 0.9, "pop_pct": 35}}
    lists = {name: [1, 2] for name in C.CONDITIONS}
    lists["deep_cut"] = lists["hidden_gem"] = [2, 1]
    assert explain_cell(lists, films, k=2)["joint_top10"] == [2, 1]
    assert dist_from_history([1], films) == pytest.approx(0.2)
    for f in films.values():
        del f["als_score"]
    assert explain_cell(lists, films, k=2)["joint_top10"] == [1, 2]


def test_same_order_for_all_agents_and_neither_score_in_prompt():
    group = load_sets("als")["sets"][0]
    first = make_request("reference", group, 0, 0, "A")
    for cond in C.CONDITIONS:
        request = make_request(cond, group, 0, 0, "B")
        assert request["order"] == first["order"]
        redacted = copy.deepcopy(group)
        for film in redacted["candidates"]:
            for field in ("als_score", "content_score", "pop_pct", "n_ratings", "group"):
                del film[field]
        assert request == make_request(cond, redacted, 0, 0, "B")


def test_als_does_not_resume_content_and_detects_changed_candidates(tmp_path, monkeypatch):
    als = load_sets("als")
    monkeypatch.setattr(C, "OUT_DIR", tmp_path / "pilot")
    path = save_sets(als)
    assert path.parent == tmp_path / "pilot_als"
    assert not C.OUT_DIR.exists()
    store = RunStore(path.parent / "runs.jsonl", als)
    store.append({"run_id": "A-s0-o0-reference"})
    assert store.records()[0]["candidate_sha256"] == fingerprint(als)
    different = copy.deepcopy(als)
    different["sets"][0]["candidates"][0]["als_score"] += 0.001
    with pytest.raises(ValueError, match="different candidates"):
        RunStore(store.path, different).records()
    with pytest.raises(RuntimeError, match="Archive"):
        save_sets(different)
    assert load_sets("als") == als
    store.path.write_text(json.dumps({"run_id": "A-s0-o0-reference"}), encoding="utf-8")
    with pytest.raises(ValueError, match="different recommender"):
        store.records()


def test_frozen_als_baseline_is_sorted_and_history_matches_content():
    als = load_sets("als")
    report = compare(load_sets(), als)
    assert "Mean distance, ALS" in report
    for group in als["sets"]:
        assert str(group["user_id"]) in report
    als["sets"][0]["candidates"].reverse()
    with pytest.raises(ValueError, match="baseline order"):
        validate_sets(als, "als")


def test_runner_resumes_only_its_als_grid_without_a_model_download(tmp_path, monkeypatch):
    class Stub:
        def __init__(self, model_id, constrained):
            self.model_id, self.constrained = model_id, constrained

        def generate(self, messages, schema, max_new_tokens):
            ids = schema["properties"]["ranking"]["items"]["enum"]
            return {"text": json.dumps({"ranking": ids[:10], "rationale": "test", "key_trait": "none"})}

    als = load_sets("als")
    monkeypatch.setattr(C, "OUT_DIR", tmp_path / "pilot")
    directory = save_sets(als).parent
    monkeypatch.setitem(sys.modules, "pilot.llm", SimpleNamespace(LocalLLM=Stub))
    monkeypatch.setattr(sys, "argv", ["pilot.run", "--recommender", "als", "--model", "stub",
                                     "--limit", "1", "--no-mlflow"])
    run.main()
    run.main()
    calls = RunStore(directory / "runs.jsonl", als).records()
    assert [r["condition"] for r in calls] == ["reference", "flip_niche"]
    assert calls[0]["order"] == calls[1]["order"]
    assert all(r["recommender"] == "als" and r["valid"] for r in calls)
    design = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    assert design["als"] == als["als"] and design["model_id"] == "stub"
    assert not C.OUT_DIR.exists()


@pytest.mark.skipif(not (C.DATA_DIR / "ratings.dat").exists(), reason="needs MovieLens 1M")
def test_real_als_keeps_the_pilot_design_and_excludes_every_rated_movie():
    ratings = load_ratings()
    original = load_sets()
    als = prepare(recommender="als")
    assert als["als"]["positive_pairs"] == int((ratings.rating >= 4).sum())
    validate_sets(als, "als")
    compare(original, als)
    for group in als["sets"]:
        seen = set(ratings.loc[ratings.user_id == group["user_id"], "movie_id"])
        for film in group["candidates"]:
            assert film["movie_id"] not in seen
            assert film["n_ratings"] >= C.MIN_RATINGS
            if film["group"] == "popular":
                assert film["pop_pct"] >= C.POPULAR_PCT
            else:
                assert film["pop_pct"] <= C.LONG_TAIL_PCT
