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

import json
import warnings
from pathlib import Path

from pilot import config as C

MLFLOW_DIR = C.OUT_DIR / "mlflow"
EXPERIMENT = "persona-pilot"


class RunStore:
    """Append-only JSONL store; lets an interrupted run resume where it stopped."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def done_ids(self) -> set[str]:
        return {r["run_id"] for r in self.records()}

    def append(self, record: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class MLflowLogger:
    """Logs one MLflow run per agent call. Never lets a logging error stop the experiment."""

    def __init__(self, directory: Path = MLFLOW_DIR, experiment: str = EXPERIMENT):
        self.ok = False
        try:
            import mlflow

            directory.mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(f"sqlite:///{directory / 'mlflow.db'}")
            if mlflow.get_experiment_by_name(experiment) is None:
                mlflow.create_experiment(experiment, artifact_location=(directory / "artifacts").as_uri())
            mlflow.set_experiment(experiment)
            self.mlflow = mlflow
            self.ok = True
        except Exception as e:  # pragma: no cover - optional dependency / environment
            warnings.warn(f"MLflow disabled: {e}")

    def log(self, r: dict) -> None:
        if not self.ok:
            return
        try:
            m = self.mlflow
            with m.start_run(run_name=r["run_id"]):
                m.log_params({
                    "condition": r["condition"], "wording": r["wording"],
                    "set_idx": r["set_idx"], "user_id": r["user_id"], "order_idx": r["order_idx"],
                    "model_id": r["model_id"], "constrained": r["constrained"],
                    **{f"attr_{k}": v for k, v in (r["levels"] or {}).items()},
                })
                m.set_tags({"parse_status": "valid" if r["valid"] else "invalid",
                            "key_trait": r["key_trait"] or ""})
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
        except Exception as e:  # pragma: no cover
            warnings.warn(f"MLflow logging failed for {r['run_id']}: {e}")


def rebuild(jsonl: Path = C.OUT_DIR / "runs.jsonl") -> None:
    """Re-create the MLflow store from the committed JSONL file."""
    logger = MLflowLogger()
    records = RunStore(jsonl).records()
    for r in records:
        logger.log(r)
    print(f"logged {len(records)} runs to {MLFLOW_DIR}")


if __name__ == "__main__":
    rebuild()
