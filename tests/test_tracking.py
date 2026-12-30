"""MLflow holds every model call: the pilot's, the 32M runs' and the LangGraph demo's."""

import json

import pytest

from pilot import config as C
from pilot import run32m as R
from pilot.experiment import load_sets
from pilot.tracking import MLflowLogger, RunStore, trace_graph

mlflow = pytest.importorskip("mlflow")


class FakeLLM:
    model_id, constrained, hardware = "fake", True, "stand-in"

    def generate(self, messages, schema=None, max_new_tokens=200):
        ids = schema["properties"]["ranking"]["items"]["enum"]
        text = json.dumps({"ranking": ids[:10], "rationale": "stand-in", "key_trait": "none"})
        return {"text": text, "prompt_tokens": 7, "output_tokens": 5, "seconds": 0.1, "constrained": True}


def runs(directory, experiment):
    mlflow.set_tracking_uri(f"sqlite:///{directory / 'mlflow.db'}")
    return mlflow.search_runs(experiment_names=[experiment], output_format="list")


def file(run, name):
    return mlflow.artifacts.load_text(f"{run.info.artifact_uri}/{name}")


def test_every_32m_call_is_logged_with_the_boards_fields(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(R, "MLFLOW_DIR", tmp_path / "mlflow")
    options = ["trial3", "--model", "fake", "--out", str(tmp_path), "--limit", "20"]
    for extra in ([], ["--determinism"], ["--float16"]):
        R.run(R.arguments([*options, *extra]), lambda *_: FakeLLM())
    assert len(runs(tmp_path / "mlflow", "ml32m-trial3-float16")) == 18
    logged = runs(tmp_path / "mlflow", "ml32m-trial3")
    assert len(logged) == 20 + 18 and sum(r.data.tags["repeat"] == "true" for r in logged) == 18

    saved = json.loads((tmp_path / "trial3.jsonl").read_text(encoding="utf-8").splitlines()[0])
    run = next(r for r in logged if r.info.run_name == saved["run_id"])
    assert run.data.params["prompt_version"] == "v3_genres" and run.data.params["n_orders"] == "4"
    assert run.data.params["candidate_sha256"] == saved["candidate_sha256"]
    assert {k: run.data.params[f"attr_{k}"] for k in C.SLOTS} == saved["levels"]
    assert run.data.tags["parse_status"] == "valid" and run.data.metrics["latency_s"] == saved["seconds_total"]
    assert file(run, "prompt.txt") == saved["prompt"]
    assert file(run, "raw_output.txt") == saved["attempts"][0]["text"]
    assert json.loads(file(run, "output.json"))["candidate_order"] == saved["order"]

    # On another computer the store is filled from the JSON lines. Doing that twice adds nothing.
    monkeypatch.setattr(R, "MLFLOW_DIR", tmp_path / "elsewhere")
    for _ in range(2):
        R.rebuild_mlflow(tmp_path, "trial3")
        assert [len(runs(tmp_path / "elsewhere", name)) for name in ("ml32m-trial3", "ml32m-trial3-float16")] == [38, 18]
    assert "56 calls are in" in capsys.readouterr().out


def test_each_run_has_its_own_place_in_the_store(tmp_path, monkeypatch):
    """Trials 1 and 3 ask some of the same questions, so their calls have the same names."""
    monkeypatch.setattr(R, "MLFLOW_DIR", tmp_path / "mlflow")
    for run in R.RUNS:
        R.run(R.arguments([run, "--model", "fake", "--out", str(tmp_path), "--limit", "2"]), lambda model: FakeLLM())
    settings = {run: {(r.data.params["prompt_version"], r.data.params["order_strategy"]) for r in runs(tmp_path / "mlflow", f"ml32m-{run}")}
                for run in R.RUNS}
    assert settings == {"trial1": {("v3_genres", "random_v1")}, "trial2": {("v4_letters", "random_v1")},
                        "trial3": {("v3_genres", "cyclic_v2")}, "trial4_ratings": {("v5_ratings", "cyclic_v2")},
                        "trial4_no_genres": {("v6_no_genres", "cyclic_v2")},
                        "trial4_both": {("v7_ratings_no_genres", "cyclic_v2")}, "experiment": {("v5_ratings", "cyclic_v2")}}
    assert all(len(runs(tmp_path / "mlflow", f"ml32m-{run}")) == 2 for run in R.RUNS)


def test_the_first_pilot_answers_keep_their_settings(tmp_path):
    """They were saved before the settings became part of each record."""
    logger = MLflowLogger(tmp_path, "t")
    for r in RunStore(C.OUT_DIR / "runs.jsonl", load_sets()).records()[:2]:
        logger.log(r)
    params = runs(tmp_path, "t")[0].data.params
    assert params["prompt_version"] == "v1_example" and params["protocol"] == "original" and params["n_orders"] == "4"


def test_a_logging_error_warns_once_and_nothing_is_lost(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "MLFLOW_DIR", tmp_path / "mlflow")

    def broken(*args, **kwargs):
        raise OSError("disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(mlflow, "log_metrics", broken)
        with pytest.warns(UserWarning, match="disk is full") as warned:
            R.run(R.arguments(["trial3", "--model", "fake", "--out", str(tmp_path), "--limit", "5"]), lambda model: FakeLLM())
    assert sum("MLflow logging stopped" in str(w.message) for w in warned) == 1
    assert len((tmp_path / "trial3.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    R.rebuild_mlflow(tmp_path, "trial3")
    complete = [r for r in runs(tmp_path / "mlflow", "ml32m-trial3") if r.info.status == "FINISHED"]
    assert len(complete) == 5 and all("latency_s" in r.data.metrics for r in complete)


def test_the_langgraph_demo_is_traced_with_its_model_calls(tmp_path):
    pytest.importorskip("langgraph")
    from pilot.demo_graph import build_graph

    llm = FakeLLM()
    trace_graph(llm, tmp_path)
    try:
        build_graph(llm, load_sets(), None).invoke({"set_idx": 0, "order_idx": 0, "wording": "A", "agent_outputs": {}})
        mlflow.flush_trace_async_logging()
        (trace,) = mlflow.search_traces(return_type="list")
    finally:
        mlflow.langchain.autolog(disable=True)
    spans = trace.data.spans
    assert {*C.DEMO_AGENTS, "decide", "explain"} <= {s.name for s in spans}
    calls = [s for s in spans if s.name.startswith("model call")]
    assert len(calls) == 4 and all("My taste:" in s.inputs["messages"][1]["content"] and "ranking" in s.outputs["text"] for s in calls)
