"""Experiment runner (board: "a plain Python script for the experiment").

Usage:
    python -m pilot.run                      # the full pilot grid (resumes if interrupted)
    python -m pilot.run --limit 2            # smoke test: first 2 calls only
    python -m pilot.run --determinism        # re-run one cell and compare with the grid

Grid: 10 conditions x 2 candidate sets x 4 orders x 2 wordings = 160 calls.
Loop order: wording A first (set 0, then set 1), then wording B, so the most
useful half of the data exists early. Inside one (set, order, wording) cell
every condition sees exactly the same prompt except the taste block.
"""

import argparse
import datetime as dt
import json
import time

from pilot import config as C
from pilot.agent import make_request, rank
from pilot.experiment import fingerprint, load_sets
from pilot.personas import levels
from pilot.tracking import MLflowLogger, RunStore


def grid(n_sets=C.N_CANDIDATE_SETS, n_orders=C.N_ORDERS, wordings=C.WORDINGS, conditions=tuple(C.CONDITIONS)):
    for wording in wordings:
        for set_idx in range(n_sets):
            for order_idx in range(n_orders):
                for condition in conditions:
                    yield condition, set_idx, order_idx, wording


def run_id(condition, set_idx, order_idx, wording) -> str:
    return f"{wording}-s{set_idx}-o{order_idx}-{condition}"


def run_one(llm, condition, cset, set_idx, order_idx, wording, protocol="original") -> dict:
    req = make_request(condition, cset, set_idx, order_idx, wording, protocol)
    start = time.perf_counter()
    res = rank(llm, req["messages"], req["ids"])
    out = res["output"] or {}
    ranking_ids = out.get("ranking")
    return {
        **C.protocol_tags(protocol),
        "run_id": run_id(condition, set_idx, order_idx, wording),
        "condition": condition,
        "levels": levels(condition),
        "set_idx": set_idx,
        "user_id": cset["user_id"],
        "order_idx": order_idx,
        "wording": wording,
        "order": req["order"],  # movie ids in the order shown (C01..C20)
        "valid": res["valid"],
        "ranking_ids": ranking_ids,
        "ranking": [req["id_to_movie"][x] for x in ranking_ids] if ranking_ids else None,
        "rationale": out.get("rationale"),
        "key_trait": out.get("key_trait"),
        "n_attempts": len(res["attempts"]),
        "attempts": res["attempts"],
        "prompt": req["messages"][1]["content"],
        "seconds_total": round(time.perf_counter() - start, 2),
        "model_id": llm.model_id,
        "constrained": llm.constrained,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def write_design(sets: dict, constrained: bool, model_id: str = C.MODEL_ID, protocol="original") -> None:
    recommender = sets.get("recommender", "content")
    design = {
        **C.protocol_tags(protocol),
        "model_id": model_id, "decoding": "greedy (temperature 0), thinking off",
        "recommender": recommender, "candidate_sha256": fingerprint(sets),
        "constrained_json": constrained, "max_new_tokens": C.MAX_NEW_TOKENS,
        "max_retries": C.MAX_RETRIES, "conditions": C.CONDITIONS,
        "attribute_sentences": C.ATTRIBUTES, "neutral_sentences": C.NEUTRAL_SENTENCES,
        "n_sets": len(sets["sets"]), "n_orders": C.N_ORDERS, "wordings": C.WORDINGS,
        "seed_users": [s["user_id"] for s in sets["sets"]],
    }
    if recommender == "als":
        design.update(als=sets["als"], sampling=sets["sampling"], dataset=sets["dataset"])
    path = C.results_dir(recommender, protocol) / "design.json"
    path.write_text(json.dumps(design, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    C.add_grid_args(ap)
    ap.add_argument("--model", default=C.MODEL_ID)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new calls")
    ap.add_argument("--free", action="store_true", help="no constrained decoding (Pydantic + retries only)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--determinism", action="store_true", help="re-run cell A-s0-o0 and compare")
    mode.add_argument("--reference-only", action="store_true", help="only the Reference condition across all cells")
    ap.add_argument("--no-mlflow", action="store_true")
