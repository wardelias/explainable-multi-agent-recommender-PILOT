"""Tracking (board frame 1): "MLflow logs every call (run ID, persona, candidate
set and order, prompt, raw output, parse status, latency)" + a results store.

Two stores, same content:
  * results/pilot/runs.jsonl - one JSON line per call. This is the source of
    truth: it is committed, and the analysis reads only this file.
  * results/pilot/mlflow/    - an MLflow tracking store (sqlite + artifacts) for
    browsing calls in the MLflow UI. It holds absolute paths, so it is git-ignored;
    rebuild it on any machine with `python -m pilot.tracking`. The LangGraph demo adds
    its traces under the experiment "demo-graph".

The 32M runs use the same logger, with one MLflow experiment per run: see `python -m pilot.run32m trial3 --rebuild-mlflow`.

Browse:  mlflow ui --backend-store-uri sqlite:///results/pilot/mlflow/mlflow.db
"""

import argparse
import json
import logging
import warnings
from pathlib import Path

from pilot import config as C
from pilot.experiment import fingerprint, load_sets

MLFLOW_DIR = C.OUT_DIR / "mlflow"
EXPERIMENT = "persona-pilot"
SETTINGS = ("experiment", "protocol", "order_strategy", "prompt_version", "order_seed", "n_orders",
            "rationale_chars", "max_new_tokens", "hardware", "dtype")


class RunStore:
    """Append-only JSONL store; lets an interrupted run resume where it stopped."""

    def __init__(self, path: Path, sets: dict | None = None, protocol: str = "original"):
        self.path = path
        self.sets = sets
        self.protocol = protocol
        self.tags = {} if sets is None else {
            **C.protocol_tags(protocol),
            "recommender": sets.get("recommender", "content"),
            "candidate_sha256": fingerprint(sets),
        }
        path.parent.mkdir(parents=True, exist_ok=True)

    def _validate(self, record: dict) -> None:
        if self.sets is None:
            return
        if record.get("recommender", "content") != self.tags["recommender"]:
            raise ValueError(f"{self.path} contains records from a different recommender")
        digest = record.get("candidate_sha256")
        versioned = any(k in record for k in C.protocol_tags(self.protocol))
        if digest is not None or self.tags["recommender"] == "als" or versioned:
            if digest != self.tags["candidate_sha256"]:
                raise ValueError(f"{self.path} was generated with different candidates")
        # Legacy records can belong only to the original protocol. Never infer
        # the protocol from order zero, which is identical across protocols.
        if versioned:
            if any(record.get(k) != v for k, v in C.protocol_tags(self.protocol).items()):
                raise ValueError(f"{self.path} contains a different protocol or order configuration")
        elif self.protocol != "original":
            raise ValueError(f"{self.path} contains legacy records from a different protocol")
        if set(record) == {"run_id", *self.tags}:
            return  # metadata-only record, never used for an actual grid run
        from pilot.agent import make_request

        s, o, w, c = (record[k] for k in ("set_idx", "order_idx", "wording", "condition"))
        if not 0 <= s < len(self.sets["sets"]) or record["run_id"] != f"{w}-s{s}-o{o}-{c}":
            raise ValueError(f"{self.path} contains a mismatched run ID or set")
        group = self.sets["sets"][s]
        expected = make_request(c, group, s, o, w, self.protocol)
        if record["user_id"] != group["user_id"] or record["order"] != expected["order"]:
            raise ValueError(f"{self.path} contains a mismatched user or candidate order")
        if record["prompt"] != expected["messages"][1]["content"]:
            raise ValueError(f"{self.path} contains a mismatched prompt")

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for row in rows:
            self._validate(row)
        if len({r["run_id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate run IDs in {self.path}")
        return rows

    def done_ids(self) -> set[str]:
        return {r["run_id"] for r in self.records()}

    def append(self, record: dict) -> dict:
        record = {**self.tags, **record}
        self._validate(record)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def open_store(directory: Path, experiment: str):
    """Point MLflow at the store in this folder and return the module."""
    import mlflow

    logging.getLogger("mlflow").setLevel(logging.WARNING)  # keep its setup messages out of the run's progress lines
    directory = directory.resolve()  # artifact addresses must be absolute
    directory.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{directory / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(directory / "artifacts").as_uri())
    mlflow.set_experiment(experiment)
    return mlflow


class MLflowLogger:
    """Logs one MLflow run per agent call. A logging error never stops the experiment.

    A call that is already in the store is skipped, so logging the same answers again is safe.
    """

    def __init__(self, directory: Path = MLFLOW_DIR, experiment: str = EXPERIMENT):
        self.ok = False
        try:
            self.mlflow = open_store(directory, experiment)
            complete = self.mlflow.search_runs(filter_string="attributes.status = 'FINISHED'", output_format="list")
            self.logged = {run.info.run_name for run in complete}
            self.ok = True
        except Exception as e:  # pragma: no cover - optional dependency / environment
            warnings.warn(f"MLflow disabled: {e}")

    def log(self, r: dict, repeat: bool = False) -> None:
        """repeat = the call belongs to the determinism check, which asks a finished call again."""
        name = r["run_id"] + (" (repeat)" if repeat else "")
        if not self.ok or name in self.logged:
            return
        try:
            m = self.mlflow
            with m.start_run(run_name=name):
                m.log_params({
                    # the first 160 answers were saved before the settings were part of each record
                    **({} if "prompt_version" in r else C.protocol_tags("original")),
                    **{k: r[k] for k in SETTINGS if r.get(k) is not None},
                    "recommender": r.get("recommender", "content"),
                    "candidate_sha256": r.get("candidate_sha256", "legacy"),
                    "condition": r["condition"], "wording": r["wording"],
                    "set_idx": r["set_idx"], "user_id": r["user_id"], "order_idx": r["order_idx"],
                    "model_id": r["model_id"], "constrained": r["constrained"],
                    **{f"attr_{k}": v for k, v in (r["levels"] or {}).items()},
                })
                m.set_tags({"parse_status": "valid" if r["valid"] else "invalid",
                            "key_trait": r["key_trait"] or "", "repeat": str(repeat).lower()})
                m.log_metrics({
                    "latency_s": r["seconds_total"], "n_attempts": r["n_attempts"],
                    "valid": float(r["valid"]),
                    "prompt_tokens": r["attempts"][0]["prompt_tokens"],
                    "output_tokens": sum(a["output_tokens"] for a in r["attempts"]),
                })
                m.log_text(r["prompt"], "prompt.txt")
                m.log_text("\n\n---- retry ----\n\n".join(a["text"] for a in r["attempts"]), "raw_output.txt")
                m.log_dict({"candidate_order": r["order"], "ranking": r["ranking"],
                            "ranking_ids": r["ranking_ids"], "rationale": r["rationale"]}, "output.json")
            self.logged.add(name)
        except Exception as e:
            self.ok = False  # one warning, not one per call: the answer itself is in the JSON lines
            warnings.warn(f"MLflow logging stopped at {name}: {e}. The answers are still saved as JSON lines. "
                          "Rebuild the MLflow store from them later.")


def trace_graph(llm, directory: Path) -> None:
    """Record the LangGraph demo: every node, and the prompt, raw output and time of each model call."""
    try:
        mlflow = open_store(directory, "demo-graph")
        mlflow.langchain.autolog()
        if llm is not None:
            llm.generate = mlflow.trace(llm.generate, name="model call", span_type="LLM")
    except Exception as e:  # pragma: no cover - optional dependency / environment
        warnings.warn(f"MLflow disabled: {e}")


def rebuild(recommender: str = "content", protocol: str = "original") -> None:
    """Fill the MLflow store from the saved answers (main grid and determinism check)."""
    directory, sets = C.results_dir(recommender, protocol), load_sets(recommender)
    logger, n = MLflowLogger(directory / "mlflow"), 0
    for name, repeat in (("runs", False), ("determinism", True)):
        for r in RunStore(directory / f"{name}.jsonl", sets, protocol).records():
            logger.log(r, repeat)
            n += 1
    if logger.ok:
        print(f"{n} calls are in {directory / 'mlflow'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    C.add_grid_args(parser)
    rebuild(**vars(parser.parse_args()))
