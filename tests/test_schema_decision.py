import json

import pytest

from pilot.decision import agent_shapley, borda, joint_top, leave_one_out, shapley
from pilot.explain import condition_with_flips
from pilot.schema import json_schema, validate

IDS = [f"C{i:02d}" for i in range(1, 21)]


def answer(ranking, trait="niche"):
    return json.dumps({"ranking": ranking, "rationale": "because", "key_trait": trait})


def test_valid_answer_passes():
    out, err = validate(answer(IDS[:10]), IDS)
    assert err is None and out.ranking == IDS[:10] and out.key_trait == "niche"


@pytest.mark.parametrize("ranking, fragment", [
    (IDS[:9] + ["C01"], "more than once"),
    (IDS[:9] + ["C99"], "unknown IDs"),
    (IDS[:9], "at least 10"),
])
def test_invalid_rankings_give_a_useful_error(ranking, fragment):
    out, err = validate(answer(ranking), IDS)
    assert out is None and fragment in err


def test_bad_key_trait_and_bad_json():
    assert validate(answer(IDS[:10], trait="weather"), IDS)[0] is None
    assert validate("no json here", IDS)[1] == "the answer contained no JSON object"


def test_schema_puts_ranking_first_and_limits_ids():
    s = json_schema(IDS)
    assert s["required"][0] == "ranking"
    assert s["properties"]["ranking"]["items"]["enum"] == IDS
    assert s["properties"]["ranking"]["minItems"] == s["properties"]["ranking"]["maxItems"] == 10


def test_borda_points_and_tie_break():
    lists = {"a": [1, 2, 3], "b": [2, 1, 4]}
    table = borda(lists, tie_score={3: 0.1, 4: 0.9}, k=3)
    pts = {r["movie_id"]: r["points"] for r in table}
    assert pts == {1: 5, 2: 5, 3: 1, 4: 1}
    # 1 and 2 tie on points and have no score -> by id; 3 and 4 tie -> higher score first
    assert [r["movie_id"] for r in table] == [1, 2, 4, 3]


def test_agent_shapley_is_efficient_and_symmetric():
    lists = {
        "a": list(range(0, 10)),
        "b": list(range(0, 10)),
        "c": list(range(5, 15)),
        "d": list(range(10, 20)),
    }
    tie = {m: -m for m in range(20)}
    phi = agent_shapley(lists, tie)
    assert sum(phi.values()) == pytest.approx(1.0)  # v(all agents) = 1
    assert phi["a"] == pytest.approx(phi["b"])  # identical agents get identical credit
    assert len(joint_top(lists, tie)) == 10


def test_shapley_additive_game():
    phi = shapley(["x", "y"], lambda s: 2 * ("x" in s) + 5 * ("y" in s))
    assert phi == {"x": pytest.approx(2), "y": pytest.approx(5)}


def test_leave_one_out_matches_rerunning_borda_without_the_agent():
    lists = {"a": list(range(10)), "b": list(range(10)), "c": list(range(10, 20))}
    tie = {m: 0 for m in range(20)}
    joint = set(joint_top(lists, tie))
    loo = leave_one_out(lists, tie)
    # without c, a and b agree on films 0..9, so that becomes the top 10
    assert (joint - set(loo["c"]["removed"])) | set(loo["c"]["added"]) == set(range(10))
    assert set(loo["c"]["removed"]) <= set(range(10, 20))


def test_counterfactual_conditions_cover_every_demo_agent_subset():
    # Attribute Shapley needs the Reference with every subset of each demo agent's flips.
    for flips in [set(), {"niche"}, {"novelty"}, {"narrow"}, {"niche", "novelty"},
                  {"narrow", "novelty"}, {"niche", "narrow"}]:
        assert condition_with_flips(frozenset(flips)) is not None
