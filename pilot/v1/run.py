"""Run the pilot: 2 personas x 3 shuffled candidate orders = 6 model calls.

Usage:  python -m pilot.v1.run [--model Qwen/Qwen3.5-4B] [--reps 3]

For repetition r, the 20 candidates are shuffled with seed (seed + r), and BOTH
personas see that same order. Every call is saved (prompt, raw answer, parsed
answer, latency) to results/v1_basic/runs.jsonl, so the analysis can be redone
without calling the model again.
"""

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from pilot.v1.data import load_movies, pick_candidates
from pilot.v1.llm import LocalLLM
from pilot.v1.parsing import parse_output
from pilot.v1.personas import MAINSTREAM_LEVELS, build_messages

OUT_DIR = Path(__file__).resolve().parents[2] / "results" / "v1_basic"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = pick_candidates(load_movies(), seed=args.seed)
    candidates.to_csv(OUT_DIR / "candidates.csv", index=False)
    candidate_ids = set(candidates["movie_id"])

    config = {
        "model": args.model,
        "reps": args.reps,
        "seed": args.seed,
        "decoding": "greedy (do_sample=False), enable_thinking=False, max_new_tokens=256",
        "personas": list(MAINSTREAM_LEVELS),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cuda" if torch.cuda.is_available() else platform.processor() or "cpu",
    }
    (OUT_DIR / "config.json").write_text(json.dumps(config, indent=2))

    llm = LocalLLM(args.model)
    with open(OUT_DIR / "runs.jsonl", "w") as log:
        for rep in range(args.reps):
            order = candidates.sample(frac=1, random_state=args.seed + rep)
            for persona in MAINSTREAM_LEVELS:
                messages = build_messages(persona, order)
                result = llm.generate(messages)
                output, error = parse_output(result["text"], candidate_ids)
                record = {
                    "persona": persona,
                    "rep": rep,
                    "candidate_order": order["movie_id"].tolist(),
                    "messages": messages,
                    **result,
                    "valid": error is None,
                    "error": error,
                    "top10": output.top10 if output else None,
                    "reason": output.reason if output else None,
                }
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                status = "ok" if error is None else f"FAILED ({error})"
                print(f"rep {rep} {persona:<10} {result['seconds']:6.1f}s  {status}  {record['top10']}")


if __name__ == "__main__":
    main()
