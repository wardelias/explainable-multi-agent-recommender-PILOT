"""Frozen V1 data and isolated new protocols. These tests never load a model."""

import copy
import json
import re
import sys
from types import SimpleNamespace

import pytest

from pilot import config as C, run
from pilot.agent import make_request, shuffled_order
from pilot.experiment import load_sets, save_sets
from pilot.prompts import FORMAT_LINE, LEGACY_FORMAT_LINE
from pilot.tracking import RunStore


def test_all_legacy_orders_and_prompts_still_validate(tmp_path):
    sets = load_sets()
    records = RunStore(C.OUT_DIR / "runs.jsonl", sets).records()
    # These are the untouched, unversioned V1 observations distributed with the pilot.
    old = [r for r in records if "order_strategy" not in r]
    assert len(old) == 160
    assert all(r["prompt"].endswith(LEGACY_FORMAT_LINE) for r in old)
    same = []
    for r in old:
        s, o = r["set_idx"], r["order_idx"]
        new = make_request(r["condition"], sets["sets"][s], s, o, r["wording"], "balanced")
        if r["order"] == new["order"]:
            same.append(o)
    assert same == [0] * 40
    # An identical permutation at order zero cannot authenticate the protocol.
    path = tmp_path / "mixed.jsonl"
    path.write_text(json.dumps(old[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        RunStore(path, sets, "balanced").records()


@pytest.mark.parametrize("wording", C.WORDINGS)
def test_remove_only_format_line_in_diagnostic(wording):
    group = load_sets()["sets"][0]
    def request(protocol):
        return make_request("reference", group, 0, 2, wording, protocol)

    old, diagnostic, new = map(request, ("original", "format-only", "balanced"))
    assert old["order"] == diagnostic["order"] != new["order"]
    assert old["messages"][0] == new["messages"][0] == diagnostic["messages"][0]
    assert old["messages"][1]["content"].replace(LEGACY_FORMAT_LINE, FORMAT_LINE) == diagnostic["messages"][1]["content"]
    assert new["messages"][1]["content"].endswith(FORMAT_LINE)
    assert not re.search(r"C(?:\d\d|xx)", FORMAT_LINE, re.I)
    assert new["messages"][1]["content"].count("C07") == 1  # the actual candidate


def test_rotations_balance_slots_but_preserve_cyclic_neighbours():
    base = shuffled_order(20, 0, 0)
    orders = [shuffled_order(20, 0, o, "cyclic_v2") for o in range(4)]
    assert orders[0] == base
    assert [order.index(base[1]) + 1 for order in orders] == [2, 17, 12, 7]
    assert all(len(set(column)) == 4 for column in zip(*orders))
    for film in base:
        assert {order.index(film) // 5 for order in orders} == set(range(4))
        assert len({order[(order.index(film) + 1) % 20] for order in orders}) == 1
    full = [shuffled_order(20, 0, o, "cyclic_v2", n_orders=20) for o in range(20)]
    assert all(len(set(column)) == 20 for column in zip(*full))
    with pytest.raises(ValueError, match="equal size"):
        shuffled_order(20, 0, 1, "cyclic_v2", n_orders=3)
    with pytest.raises(ValueError, match="strategy"):
        shuffled_order(20, 0, 0, "unknown")


class Stub:
    def __init__(self, model_id, constrained):
        self.model_id, self.constrained = model_id, constrained

    def generate(self, messages, schema, max_new_tokens):
        ids = schema["properties"]["ranking"]["items"]["enum"]
        return {"text": json.dumps(dict(ranking=ids[:10], rationale="simulation", key_trait="none"))}


@pytest.mark.parametrize("method", ("content", "als"))
def test_protocol_roundtrip_and_resume(tmp_path, monkeypatch, method):
    sets = load_sets(method)
    monkeypatch.setattr(C, "OUT_DIR", tmp_path / "pilot")
    monkeypatch.setitem(sys.modules, "pilot.llm", SimpleNamespace(LocalLLM=Stub))
    save_sets(sets)

    def invoke(protocol, *args):
        monkeypatch.setattr(sys, "argv", ["pilot.run", "--model", "stub", "--no-mlflow",
                                         "--recommender", method, "--protocol", protocol, *args])
        run.main()
        directory = C.results_dir(method, protocol)
        return RunStore(directory / "runs.jsonl", sets, protocol).records()

    assert len({C.results_dir(m, p) for m in ("content", "als") for p in C.PROTOCOLS}) == 6
    rows = invoke("balanced", "--reference-only")
    assert rows == invoke("balanced", "--reference-only")
    assert len(rows) == 16
    assert not (C.results_dir(method) / "runs.jsonl").exists()
    changed = copy.deepcopy(sets)
    changed["sets"][0]["candidates"][0]["title"] += " edited"
    with pytest.raises(RuntimeError, match="Archive"):
        save_sets(changed)
    v1 = invoke("original", "--reference-only")
    diag = invoke("format-only", "--reference-only")
    assert [r["order"] for r in diag] == [r["order"] for r in v1]
    assert [r["order"] for r in rows] != [r["order"] for r in v1]
    assert rows[0]["candidate_sha256"] == v1[0]["candidate_sha256"] == diag[0]["candidate_sha256"]
    assert rows[0]["prompt_version"] == diag[0]["prompt_version"] == "v2_no_example"
    assert rows[0]["order_strategy"] == "cyclic_v2"
    assert v1[0]["order_strategy"] == "random_v1"
    assert v1[0]["prompt_version"] == "v1_example"
    assert len(invoke("balanced", "--limit", "1")) == 17
    directory = C.results_dir(method, "balanced")
    assert json.loads((directory / "design.json").read_text())["protocol"] == "balanced"
    path = directory / "runs.jsonl"
    for changes, reason in [
        ({"order_strategy": "random_v1"}, "protocol"), ({"prompt_version": "v1_example"}, "protocol"),
        ({"order_seed": -1}, "protocol"), ({"prompt": "edited"}, "prompt"),
        ({"order": rows[0]["order"][::-1]}, "order"),
    ]:
        path.write_text(json.dumps({**rows[0], **changes}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=reason):
            invoke("balanced", "--limit", "0")


def test_compare_format_uses_matched_exposures_and_rejects_other_changes():
    from pilot.compare_format import compare

    rows = RunStore(C.OUT_DIR / "runs.jsonl", load_sets()).records()
    original = [r for r in rows if r["order_idx"] == 0]
    planned = [r["run_id"] for r in original]
    assert len(planned) == 40
    revised = copy.deepcopy(original)
    for r in revised:
        r["prompt"] = r["prompt"].replace(LEGACY_FORMAT_LINE, FORMAT_LINE)
    result = compare(rows, revised, planned)
    assert result["before"] == result["after"] == 7
    assert result["pairs"] == result["first_half_before"] == 40
    assert result["lost"] == result["gained"] == 0
    revised.pop()
    revised[1]["valid"] = False
    reduced = compare(rows, revised, planned)
    assert reduced["missing"] == reduced["invalid"] == 1 and reduced["pairs"] == 38
    for key, value in [("model_id", "other"), ("order", []), ("prompt", "unmatched")]:
        with pytest.raises(ValueError):
            compare(rows, [{**revised[0], key: value}], planned)
