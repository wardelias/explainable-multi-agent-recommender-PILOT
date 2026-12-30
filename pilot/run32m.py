"""Main experiment on MovieLens 32M: the agents re-rank the saved candidate lists.

    python -m pilot.run32m trial4_ratings             # one of the three versions of trial 4: 144 calls
    python -m pilot.run32m experiment                 # the ten experiment users: 1,440 calls
    python -m pilot.run32m experiment --determinism   # repeat 18 finished calls and compare
    python -m pilot.run32m trial3 --float16           # repeat them in fp16: faster, and the same lists?

Stop at any time and run the same command again: finished calls are skipped.
Kaggle ends a session after 12 hours: --hours 10.5 stops in time.
In Colab, add --out /content/drive/MyDrive/main32m so answers survive a disconnect.

Design (board frame 2 and work plan): 16 personas (4 attributes x 2 levels) + 2 controls
= 18 conditions, 10 users, 4 rotated film orders, 2 wordings. Differences from the 1M pilot:
the prompt names the user's favourite genres, shows no example IDs and has tidier film
titles, and an agent may write a longer rationale.

RUNS holds the settings of the experiment and of the trials before it. In the first two
trials, as in the pilot, first place always went to one of the first nine films in the shown
list, with the labels C01 to C20 as well as A to T. So the experiment shows each list in four
rotated orders: every film is in the top quarter once, and in each other quarter once.

In the third trial the 9B model hardly followed the popularity sentence. The fourth trial asked it
the same questions in three other ways. By the rule in pilot/compare_prompts.py, written before that
trial, the experiment asks the 9B model and shows how many viewers rated each film
(results/main_ml32m/prompts_comparison.md).

Every call is saved as one JSON line and logged in MLflow (results/main_ml32m/mlflow).
The MLflow store holds absolute paths, so on another computer fill it from the JSON lines:
    python -m pilot.run32m experiment --rebuild-mlflow
"""

import argparse
import datetime as dt
import itertools
import json
import re
import statistics
import time
from pathlib import Path
from typing import NamedTuple

from pilot import config as C
from pilot.agent import rank, shuffled_order
from pilot.data32m import OUT_PATH
from pilot.experiment import fingerprint, validate_sets
from pilot.prompts import build_messages, candidate_id
from pilot.tracking import MLflowLogger, RunStore

RESULTS_DIR = C.ROOT / "results" / "main_ml32m"
MLFLOW_DIR = RESULTS_DIR / "mlflow"
TOP_GENRES = 3
PROMPT_VERSIONS = {  # (film labels, favourite genres named, number of ratings shown)
    ("numbers", True, False): "v3_genres",
    ("letters", True, False): "v4_letters",
    ("numbers", True, True): "v5_ratings",
    ("numbers", False, False): "v6_no_genres",
    ("numbers", False, True): "v7_ratings_no_genres",
}
RATIONALE_CHARS = 400  # the pilot's limit of 200 cut nearly every rationale in mid-sentence
MAX_NEW_TOKENS = 300


class Run(NamedTuple):
    users: str  # "dry_run" = the separate trial user, "experiment" = the ten users
    model: str
    ids: str  # "numbers" = C01 to C20, "letters" = A to T
    orders: str  # "random_v1" = shuffled again each time, "cyclic_v2" = shuffled once, then rotated
    n_orders: int
    genres: bool = True  # name the user's favourite genres, as in the work plan
    ratings: bool = False  # say how many viewers rated each film


REPEATS = ("determinism", "float16")  # 18 finished calls again: in the same way, or in fp16 instead of bf16
RUNS = {
    "trial1": Run("dry_run", C.MODEL_ID, "numbers", "random_v1", 3),
    "trial2": Run("dry_run", C.MODEL_ID, "letters", "random_v1", 3),
    "trial3": Run("dry_run", C.FINAL_MODEL_ID, "numbers", "cyclic_v2", 4),
    "trial4_ratings": Run("dry_run", C.FINAL_MODEL_ID, "numbers", "cyclic_v2", 4, ratings=True),
    "trial4_no_genres": Run("dry_run", C.FINAL_MODEL_ID, "numbers", "cyclic_v2", 4, genres=False),
    "trial4_both": Run("dry_run", C.FINAL_MODEL_ID, "numbers", "cyclic_v2", 4, genres=False, ratings=True),
    "experiment": Run("experiment", C.FINAL_MODEL_ID, "numbers", "cyclic_v2", 4, ratings=True),
}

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


def make_request(condition: str, cset: dict, set_idx: int, order_idx: int, wording: str, run: str = "experiment") -> dict:
    """Within one (user, order, wording) only the persona block differs between conditions."""
    how = RUNS[run]
    order = shuffled_order(len(cset["candidates"]), set_idx, order_idx, how.orders, n_orders=how.n_orders)
    shown = [{**cset["candidates"][i], "title": tidy_title(cset["candidates"][i]["title"])} for i in order]
    history = [{**h, "title": tidy_title(h["title"])} for h in cset["history"]]
    labels = [candidate_id(i, how.ids) for i in range(1, len(shown) + 1)]
    return {
        "messages": build_messages(history, taste_sentences(condition), shown, wording,
                                   "v2_no_example", favourite_genres(cset) if how.genres else None, how.ids, how.ratings),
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


def grid(sets: dict, run: str = "experiment"):
    """Wording A first, so one full wording exists early."""
    users = [i for i, s in enumerate(sets["sets"]) if s["role"] == RUNS[run].users]
    for wording in C.WORDINGS:
        for set_idx in users:
            for order_idx in range(RUNS[run].n_orders):
                for condition in CONDITIONS:
                    yield condition, set_idx, order_idx, wording


def run_id(condition, set_idx, order_idx, wording, run="experiment") -> str:
    return f"{wording}-s{set_idx}-o{order_idx}-{condition}" + ("-letters" if RUNS[run].ids == "letters" else "")


class Store(RunStore):
    """The pilot's append-only JSONL store, checked against this experiment's prompts.

    One file per run (trial3.jsonl), and one for each kind of repeated calls (trial3_determinism.jsonl).
    """

    def __init__(self, folder: Path, run: str, sets: dict, repeat: str = ""):
        self.path, self.run, self.sets = folder / f"{'_'.join(filter(None, (run, repeat)))}.jsonl", run, sets
        how = RUNS[run]
        self.tags = {"experiment": "main_ml32m", "recommender": "als", "order_strategy": how.orders,
                     "order_seed": C.ORDER_SEED, "n_orders": how.n_orders,
                     "prompt_version": PROMPT_VERSIONS[how.ids, how.genres, how.ratings], "candidate_sha256": fingerprint(sets)}

    def _validate(self, record: dict) -> None:
        if any(record.get(k) != v for k, v in self.tags.items()):
            raise ValueError(f"{self.path} was written with different candidates or settings")
        cell = tuple(record[k] for k in ("condition", "set_idx", "order_idx", "wording"))
        expected = make_request(cell[0], self.sets["sets"][cell[1]], *cell[1:], self.run)
        if (record["run_id"] != run_id(*cell, self.run) or record["order"] != expected["order"]
                or record["prompt"] != expected["messages"][1]["content"]):
            raise ValueError(f"{self.path}: {record['run_id']} does not match the current prompts")


def run_one(llm, sets: dict, run: str, condition, set_idx, order_idx, wording) -> dict:
    cset = sets["sets"][set_idx]
    req = make_request(condition, cset, set_idx, order_idx, wording, run)
    start = time.perf_counter()
    res = rank(llm, req["messages"], req["ids"], rationale_chars=RATIONALE_CHARS, max_new_tokens=MAX_NEW_TOKENS)
    out = res["output"] or {}
    ranking_ids = out.get("ranking")
    spec = CONDITIONS[condition]
    return {
        "run_id": run_id(condition, set_idx, order_idx, wording, run),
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
        "dtype": getattr(llm, "dtype", None),
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def mlflow_logger(run: str, repeat: str = "") -> MLflowLogger:
    return MLflowLogger(MLFLOW_DIR, f"ml32m-{run}" + ("-float16" if repeat == "float16" else ""))


def rebuild_mlflow(folder: Path, run: str) -> None:
    """Fill the MLflow store from the saved answers in this folder."""
    sets, n = load_sets(), 0
    for repeat in ("", *REPEATS):
        records = Store(folder, run, sets, repeat).records()
        logger = mlflow_logger(run, repeat) if records else None
        for record in records:
            logger.log(record, bool(repeat))
            n += logger.ok
    print(f"{n} calls are in {MLFLOW_DIR}")


def run(args, make_llm) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    sets = load_sets()
    model = args.model or RUNS[args.run].model
    store = Store(args.out, args.run, sets)
    finished = previous = store.records()
    cells = list(grid(sets, args.run))
    repeat = "determinism" if args.determinism else "float16" if args.float16 else ""

    if repeat:
        by_id = {r["run_id"]: r for r in finished}
        first_user = cells[0][1]
        cells = [t for t in cells if t[1:] == (first_user, 0, "A") and run_id(*t, args.run) in by_id]
        if len(cells) < len(CONDITIONS):
            raise SystemExit(f"Finish the first {len(CONDITIONS)} calls in {store.path} first")
        store = Store(args.out, args.run, sets, repeat)
        previous = store.records()

    if any(r["model_id"] != model for r in finished + previous):
        raise SystemExit(f"A different model produced the existing answers in {args.out}")
    done = {r["run_id"] for r in previous}
    todo = [t for t in cells if run_id(*t, args.run) not in done][: args.limit]
    n_done = sum(run_id(*t, args.run) in done for t in cells)
    print(f"{args.run}{f', repeated calls ({repeat})' if repeat else ''}: "
          f"{n_done} of {len(cells)} already done, {len(todo)} to run", flush=True)

    if todo:
        llm = make_llm(model, "float16") if args.float16 else make_llm(model)
        logger = None if args.no_mlflow else mlflow_logger(args.run, repeat)
        started = time.perf_counter()
        for i, cell in enumerate(todo, start=1):
            record = store.append(run_one(llm, sets, args.run, *cell))
            if logger:
                logger.log(record, bool(repeat))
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
          + (f" -> about {typical * total / 3600:.1f} hours for the {total:,} calls of the experiment"
             if model == RUNS["experiment"].model else ""))
    if repeat:
        same = [r["valid"] and r["ranking"] == by_id[r["run_id"]]["ranking"] for r in records]
        print(f"{repeat}: {sum(same)}/{len(same)} repeated calls gave the identical top-10")


def load_model(model_id: str, dtype: str = "bfloat16"):
    import torch

    memory = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 1e9
    if model_id == C.FINAL_MODEL_ID and memory < 20:
        raise SystemExit(f"{model_id} needs about 20 GB of GPU memory and this machine has {memory:.0f} GB. "
                         "Use Kaggle with GPU T4 x2, or a GPU with 24 GB.")
    from pilot.llm import LocalLLM  # heavy import only when actually running

    return LocalLLM(model_id, dtype=dtype)


def arguments(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", choices=RUNS, help="a trial with the separate trial user, or the experiment")
    again = ap.add_mutually_exclusive_group()
    again.add_argument("--determinism", action="store_true", help="repeat 18 finished calls and compare")
    again.add_argument("--float16", action="store_true", help="repeat them with fp16 numbers instead of bf16")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new calls")
    ap.add_argument("--hours", type=float, default=None, help="stop after this many hours")
    ap.add_argument("--model", default=None, help="another model than the one in RUNS")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR, help="folder for the answers")
    ap.add_argument("--no-mlflow", action="store_true", help="save JSON lines only")
    ap.add_argument("--rebuild-mlflow", action="store_true", help="fill the MLflow store from the saved answers, then stop")
    return ap.parse_args(argv)


def main() -> None:
    args = arguments()
    if args.rebuild_mlflow:
        rebuild_mlflow(args.out, args.run)
    else:
        run(args, load_model)


if __name__ == "__main__":
    main()
