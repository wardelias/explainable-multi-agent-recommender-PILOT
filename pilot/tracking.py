"""Tracking (board frame 1): "MLflow logs every call (run ID, persona, candidate
set and order, prompt, raw output, parse status, latency)" + a results store.

Two stores, same content:
  * results/pilot/runs.jsonl - one JSON line per call. This is the source of
    truth: it is committed, and the analysis reads only this file.
  * results/pilot/mlflow/    - an MLflow tracking store (sqlite + artifacts) for
    browsing calls in the MLflow UI. It holds absolute paths, so it is git-ignored;
    rebuild it on any machine with `python -m pilot.tracking`.

Browse:  mlflow ui --backend-store-uri sqlite:///results/pilot/mlflow/mlflow.db
"""

import argparse
import json
import warnings
from pathlib import Path

from pilot import config as C
from pilot.experiment import fingerprint, load_sets

MLFLOW_DIR = C.OUT_DIR / "mlflow"
EXPERIMENT = "persona-pilot"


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


class MLflowLogger:
    """Logs one MLflow run per agent call. Never lets a logging error stop the experiment."""

    def __init__(self, directory: Path = MLFLOW_DIR, experiment: str = EXPERIMENT):
