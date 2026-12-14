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
from pilot.personas import levels
from pilot.tracking import MLflowLogger, RunStore


def load_sets() -> dict:
    path = C.OUT_DIR / "candidate_sets.json"
    if not path.exists():
        from pilot.data import prepare

        C.OUT_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(prepare(), indent=1, ensure_ascii=False))
    return json.loads(path.read_text())


def grid(n_sets=C.N_CANDIDATE_SETS, n_orders=C.N_ORDERS, wordings=C.WORDINGS, conditions=tuple(C.CONDITIONS)):
    for wording in wordings:
        for set_idx in range(n_sets):
            for order_idx in range(n_orders):
                for condition in conditions:
                    yield condition, set_idx, order_idx, wording


def run_id(condition, set_idx, order_idx, wording) -> str:
    return f"{wording}-s{set_idx}-o{order_idx}-{condition}"


def run_one(llm, condition, cset, set_idx, order_idx, wording) -> dict:
    req = make_request(condition, cset, set_idx, order_idx, wording)
    start = time.perf_counter()
    res = rank(llm, req["messages"], req["ids"])
    out = res["output"] or {}
    ranking_ids = out.get("ranking")
    return {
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


def write_design(sets: dict, constrained: bool) -> None:
    design = {
        "model_id": C.MODEL_ID, "decoding": "greedy (temperature 0), thinking off",
        "constrained_json": constrained, "max_new_tokens": C.MAX_NEW_TOKENS,
        "max_retries": C.MAX_RETRIES, "conditions": C.CONDITIONS,
        "attribute_sentences": C.ATTRIBUTES, "neutral_sentences": C.NEUTRAL_SENTENCES,
        "n_sets": C.N_CANDIDATE_SETS, "n_orders": C.N_ORDERS, "wordings": C.WORDINGS,
        "seed_users": [s["user_id"] for s in sets["sets"]],
    }
    (C.OUT_DIR / "design.json").write_text(json.dumps(design, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.MODEL_ID)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new calls")
    ap.add_argument("--free", action="store_true", help="no constrained decoding (Pydantic + retries only)")
    ap.add_argument("--determinism", action="store_true", help="re-run cell A-s0-o0 and compare")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    from pilot.llm import LocalLLM  # heavy import only when actually running

    sets = load_sets()
    write_design(sets, not args.free)
    if args.determinism:
        store = RunStore(C.OUT_DIR / "determinism.jsonl")
        todo = list(grid(n_sets=1, n_orders=1, wordings=("A",)))
    else:
        store = RunStore(C.OUT_DIR / "runs.jsonl")
        todo = list(grid())
    done = store.done_ids()
    todo = [t for t in todo if run_id(*t) not in done][: args.limit]
    print(f"{len(done)} calls already done, {len(todo)} to run", flush=True)
    if not todo:
        return

    llm = LocalLLM(args.model, constrained=not args.free)
    logger = None if args.no_mlflow or args.determinism else MLflowLogger()
    started = time.perf_counter()
    for i, (condition, set_idx, order_idx, wording) in enumerate(todo, start=1):
        record = run_one(llm, condition, sets["sets"][set_idx], set_idx, order_idx, wording)
        store.append(record)
        if logger:
            logger.log(record)
        per_call = (time.perf_counter() - started) / i
        print(
            f"[{i}/{len(todo)}] {record['run_id']:<26} valid={record['valid']} "
            f"attempts={record['n_attempts']} {record['seconds_total']:.0f}s "
            f"key_trait={record['key_trait']} | ETA {per_call * (len(todo) - i) / 60:.0f} min",
            flush=True,
        )

    if args.determinism:
        grid_runs = {r["run_id"]: r for r in RunStore(C.OUT_DIR / "runs.jsonl").records()}
        same = [r["ranking"] == grid_runs[r["run_id"]]["ranking"] for r in store.records()
                if r["run_id"] in grid_runs]
        print(f"determinism: {sum(same)}/{len(same)} re-runs gave the identical top-10")


if __name__ == "__main__":
    main()
