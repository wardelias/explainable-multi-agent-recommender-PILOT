"""Main experiment on MovieLens 32M: the agents re-rank the saved candidate lists.

    python -m pilot.run32m --dry-run       # the separate trial user first: 108 calls, Qwen3.5-4B
    python -m pilot.run32m                 # the ten experiment users: 1,080 calls, Qwen3.5-9B
    python -m pilot.run32m --determinism   # repeat 18 finished calls and compare

Stop at any time and run the same command again: finished calls are skipped.
In Colab, add --out /content/drive/MyDrive/main32m so answers survive a disconnect.
Kaggle ends a session after 12 hours: --hours 11 stops in time.

Design (board frame 2 and work plan): 16 personas (4 attributes x 2 levels) + 2 controls
= 18 conditions, 10 users, 3 candidate orders, 2 wordings. Differences from the 1M pilot:
the prompt names the user's favourite genres, shows no example IDs and has tidier film
titles, and an agent may write a longer rationale.

--ids letters labels the films A to T instead of C01 to C20. With numbers the first place
always went to C01-C09 (pilot/compare_ids.py says why), so a second trial with letters comes
before the experiment. --mirrored then shows every list upside down: 54 more calls that tell
whether a film wins because of what it is or because of where it stands. Each kind of answer has
its own file (dry_run_letters.jsonl, dry_run_letters_mirrored.jsonl).
python -m pilot.compare_ids compares the two trials.

Every call is saved as one JSON line and logged in MLflow (results/main_ml32m/mlflow).
The MLflow store holds absolute paths, so on another computer fill it from the JSON lines:
    python -m pilot.run32m --rebuild-mlflow
"""

import argparse
import datetime as dt
import itertools
import json
import re
import statistics
import time
from pathlib import Path

from pilot import config as C
from pilot.agent import rank, shuffled_order
from pilot.data32m import OUT_PATH
from pilot.experiment import fingerprint, validate_sets
from pilot.prompts import build_messages, candidate_id
from pilot.tracking import MLflowLogger, RunStore

RESULTS_DIR = C.ROOT / "results" / "main_ml32m"
MLFLOW_DIR = RESULTS_DIR / "mlflow"
N_ORDERS = 3  # for four rotated orders (a proposal on the board): 4 here and "cyclic_v2" below
TOP_GENRES = 3
PROMPT_VERSIONS = {"numbers": "v3_genres", "letters": "v4_letters"}  # how the films are labelled
CHECKS = ("", "determinism", "mirrored")  # "" = the grid itself; the others ask part of it again
RATIONALE_CHARS = 400  # the pilot's limit of 200 cut nearly every rationale in mid-sentence
MAX_NEW_TOKENS = 300
TAGS = {"experiment": "main_ml32m", "recommender": "als",
        "order_strategy": "random_v1", "order_seed": C.ORDER_SEED, "n_orders": N_ORDERS}

# "mainstream-broad-similar-blue" ... "niche-narrow-different-green", then the two controls.
CONDITIONS = {
    **{"-".join(values): dict(zip(C.SLOTS, values))
       for values in itertools.product(*(C.ATTRIBUTES[slot] for slot in C.SLOTS))},
    "no_persona": None,
    "neutral": "neutral",
}

ARTICLE = r"(The|A|An|Les|La|Le|L'|Il|El|Das|Der|Die)"


def tidy_title(title: str) -> str:
    """'Hunt, The (Jagten) (2012)' -> 'The Hunt (Jagten) (2012)', also inside the brackets.

    pilot.data.readable_title only handles titles without a second name. The saved
    candidate file is left as it is; this applies to the prompt text.
    """
    def move(name, article):
        return article + ("" if article.endswith("'") else " ") + name

    title = re.sub(r"\((a\.k\.a\. )?([^()]*), " + ARTICLE + r"\)",
                   lambda m: f"({m[1] or ''}{move(m[2], m[3])})", title)
    return re.sub(r"^([^(]*?), " + ARTICLE + r"(?= \()", lambda m: move(m[1], m[2]), title)


def favourite_genres(cset: dict) -> list[str]:
    """The user's most frequent genres among liked films. IMAX is a format, not a genre."""
    ranked = sorted(cset["liked_genres"].items(), key=lambda kv: (-kv[1], kv[0]))
    return [genre for genre, _ in ranked if genre != "IMAX"][:TOP_GENRES]


def taste_sentences(condition: str) -> list[str] | None:
    spec = CONDITIONS[condition]
    if spec is None:
        return None
    if spec == "neutral":
        return list(C.NEUTRAL_SENTENCES)
    return [C.ATTRIBUTES[slot][spec[slot]] for slot in C.SLOTS]


def make_request(condition: str, cset: dict, set_idx: int, order_idx: int, wording: str, ids: str = "numbers",
                 mirrored: bool = False) -> dict:
    """Within one (user, order, wording) only the persona block differs between conditions."""
    order = shuffled_order(len(cset["candidates"]), set_idx, order_idx, TAGS["order_strategy"],
                           n_orders=N_ORDERS)
    if mirrored:
        order.reverse()
    shown = [{**cset["candidates"][i], "title": tidy_title(cset["candidates"][i]["title"])} for i in order]
    history = [{**h, "title": tidy_title(h["title"])} for h in cset["history"]]
    labels = [candidate_id(i, ids) for i in range(1, len(shown) + 1)]
    return {
        "messages": build_messages(history, taste_sentences(condition), shown, wording,
                                   "v2_no_example", favourite_genres(cset), ids),
        "ids": labels,
        "id_to_movie": {label: c["movie_id"] for label, c in zip(labels, shown)},
        "order": [c["movie_id"] for c in shown],
    }


def load_sets(path: Path = OUT_PATH) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run python -m pilot.data32m first.")
    sets = json.loads(path.read_text(encoding="utf-8"))
    validate_sets(sets, "als")
    if sets.get("dataset") != "ml-32m" or not all("liked_genres" in s for s in sets["sets"]):
        raise SystemExit(f"{path} is not a MovieLens 32M candidate file with liked_genres")
    return sets


def grid(sets: dict, role: str = "experiment", mirrored: bool = False):
    """Wording A first, so one full wording exists early. It is enough for the mirrored lists."""
    users = [i for i, s in enumerate(sets["sets"]) if s["role"] == role]
    for wording in C.WORDINGS[:1] if mirrored else C.WORDINGS:
        for set_idx in users:
            for order_idx in range(N_ORDERS):
                for condition in CONDITIONS:
                    yield condition, set_idx, order_idx, wording


def run_id(condition, set_idx, order_idx, wording, ids="numbers", mirrored=False) -> str:
    return (f"{wording}-s{set_idx}-o{order_idx}-{condition}" + ("-letters" if ids == "letters" else "")
            + ("-mirrored" if mirrored else ""))


def answers_file(folder: Path, dry_run: bool, ids: str = "numbers", check: str = "") -> Path:
    """dry_run.jsonl or runs.jsonl, with _letters and _determinism or _mirrored where they apply."""
    parts = ["dry_run" if dry_run else "runs", "letters" if ids == "letters" else "", check]
    return folder / ("_".join(filter(None, parts)) + ".jsonl")


class Store(RunStore):
    """The pilot's append-only JSONL store, checked against this experiment's prompts."""

    def __init__(self, path: Path, sets: dict, ids: str = "numbers", mirrored: bool = False):
        self.path, self.sets, self.how = path, sets, (ids, mirrored)
        self.tags = {**TAGS, "prompt_version": PROMPT_VERSIONS[ids], "candidate_sha256": fingerprint(sets)}
        if mirrored:
            self.tags["order_strategy"] += "_mirrored"
        path.parent.mkdir(parents=True, exist_ok=True)

    def _validate(self, record: dict) -> None:
        if any(record.get(k) != v for k, v in self.tags.items()):
            raise ValueError(f"{self.path} was written with different candidates or settings")
        cell = tuple(record[k] for k in ("condition", "set_idx", "order_idx", "wording"))
        expected = make_request(cell[0], self.sets["sets"][cell[1]], *cell[1:], *self.how)
        if (record["run_id"] != run_id(*cell, *self.how) or record["order"] != expected["order"]
                or record["prompt"] != expected["messages"][1]["content"]):
            raise ValueError(f"{self.path}: {record['run_id']} does not match the current prompts")


def run_one(llm, sets: dict, condition, set_idx, order_idx, wording, ids="numbers", mirrored=False) -> dict:
    cset = sets["sets"][set_idx]
    req = make_request(condition, cset, set_idx, order_idx, wording, ids, mirrored)
    start = time.perf_counter()
    res = rank(llm, req["messages"], req["ids"], rationale_chars=RATIONALE_CHARS, max_new_tokens=MAX_NEW_TOKENS)
    out = res["output"] or {}
    ranking_ids = out.get("ranking")
    spec = CONDITIONS[condition]
    return {
        "run_id": run_id(condition, set_idx, order_idx, wording, ids, mirrored),
        "condition": condition,
        "levels": spec if isinstance(spec, dict) else None,
        "set_idx": set_idx,
        "user_id": cset["user_id"],
        "order_idx": order_idx,
        "wording": wording,
        "order": req["order"],  # movie ids in the order shown
        "valid": res["valid"],
        "ranking_ids": ranking_ids,
        "ranking": [req["id_to_movie"][x] for x in ranking_ids] if ranking_ids else None,
        "rationale": out.get("rationale"),
        "key_trait": out.get("key_trait"),
        "n_attempts": len(res["attempts"]),
        "attempts": res["attempts"],
        "prompt": req["messages"][1]["content"],
        "seconds_total": round(time.perf_counter() - start, 2),
        "rationale_chars": RATIONALE_CHARS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "model_id": llm.model_id,
        "constrained": llm.constrained,
        "hardware": getattr(llm, "hardware", None),
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def rebuild_mlflow(out: Path) -> None:
    """Fill the MLflow store from the saved answers in this folder."""
    sets, logger, n = load_sets(), MLflowLogger(MLFLOW_DIR, "main-ml32m"), 0
    for dry_run, ids, check in itertools.product((True, False), PROMPT_VERSIONS, CHECKS):
        for record in Store(answers_file(out, dry_run, ids, check), sets, ids, check == "mirrored").records():
            logger.log(record, repeat=check == "determinism")
            n += 1
    if logger.ok:
        print(f"{n} calls are in {MLFLOW_DIR}")


def run(args, make_llm) -> None:
    sets = load_sets()
    model = args.model or (C.MODEL_ID if args.dry_run else C.FINAL_MODEL_ID)
    role = "dry_run" if args.dry_run else "experiment"
    main_store = Store(answers_file(args.out, args.dry_run, args.ids), sets, args.ids)
    finished = main_store.records()
    cells = list(grid(sets, role, args.mirrored))
    how = (args.ids, args.mirrored)

    if args.determinism:
        by_id = {r["run_id"]: r for r in finished}
        first_user = cells[0][1]
        cells = [t for t in cells if t[1:] == (first_user, 0, "A") and run_id(*t, args.ids) in by_id]
        if len(cells) < len(CONDITIONS):
            raise SystemExit(f"Finish the first {len(CONDITIONS)} calls in {main_store.path} first")
        store = Store(answers_file(args.out, args.dry_run, args.ids, "determinism"), sets, args.ids)
    elif args.mirrored:
        store = Store(answers_file(args.out, args.dry_run, args.ids, "mirrored"), sets, *how)
    else:
        store = main_store

    previous = finished if store is main_store else store.records()
    if any(r["model_id"] != model for r in finished + previous):
        raise SystemExit(f"A different model produced the existing answers in {args.out}")
    done = {r["run_id"] for r in previous}
    todo = [t for t in cells if run_id(*t, *how) not in done][: args.limit]
    n_done = sum(run_id(*t, *how) in done for t in cells)
    print(f"{role}{', lists upside down' if args.mirrored else ''}: {n_done} of {len(cells)} already done, "
          f"{len(todo)} to run", flush=True)

    if todo:
        llm = make_llm(model)
        logger = None if args.no_mlflow else MLflowLogger(MLFLOW_DIR, "main-ml32m")
        started = time.perf_counter()
        for i, cell in enumerate(todo, start=1):
            record = store.append(run_one(llm, sets, *cell, *how))
            if logger:
                logger.log(record, repeat=args.determinism)
            elapsed = time.perf_counter() - started
            print(f"[{i}/{len(todo)}] {record['run_id']:<40} valid={record['valid']} "
                  f"{record['seconds_total']:.0f}s | ETA {elapsed / i * (len(todo) - i) / 60:.0f} min", flush=True)
            if args.hours and elapsed > args.hours * 3600 and i < len(todo):
                print(f"Stopped after {args.hours:g} hours with {len(todo) - i} calls left. "
                      "Run the same command again to continue.")
                break

    records = store.records()
    if not records:
        return
    typical = statistics.median(r["seconds_total"] for r in records)
    total = len(list(grid(sets)))
    print(f"valid answers: {sum(r['valid'] for r in records)}/{len(records)} | median {typical:.1f}s per call "
          f"with {model.split('/')[-1]}"
          + ("" if args.dry_run else f" -> about {typical * total / 3600:.1f} hours for all {total:,} calls"))
    if args.determinism:
        same = [r["ranking"] == by_id[r["run_id"]]["ranking"] for r in records]
        print(f"determinism: {sum(same)}/{len(same)} repeated calls gave the identical top-10")


def load_model(model_id: str):
    import torch

    memory = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 1e9
    if model_id == C.FINAL_MODEL_ID and memory < 20:
        raise SystemExit(f"{model_id} needs about 20 GB of GPU memory and this machine has {memory:.0f} GB. "
                         "Use Kaggle with GPU T4 x2, or a GPU with 24 GB.")
    from pilot.llm import LocalLLM  # heavy import only when actually running

    return LocalLLM(model_id)


def arguments(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="use the separate trial user")
    check = ap.add_mutually_exclusive_group()
    check.add_argument("--determinism", action="store_true", help="repeat finished calls and compare")
    check.add_argument("--mirrored", action="store_true", help="show every film list upside down, in wording A")
    ap.add_argument("--ids", choices=PROMPT_VERSIONS, default="numbers", help="label the films C01-C20 or A-T")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new calls")
    ap.add_argument("--hours", type=float, default=None, help="stop after this many hours")
    ap.add_argument("--model", default=None, help="default: Qwen3.5-4B for the trial user, 9B for the experiment")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR, help="folder for the answers")
    ap.add_argument("--no-mlflow", action="store_true", help="save JSON lines only")
    ap.add_argument("--rebuild-mlflow", action="store_true", help="fill the MLflow store from the saved answers, then stop")
    return ap.parse_args(argv)


def main() -> None:
    args = arguments()
    if args.rebuild_mlflow:
        rebuild_mlflow(args.out)
    else:
        run(args, load_model)


if __name__ == "__main__":
    main()
