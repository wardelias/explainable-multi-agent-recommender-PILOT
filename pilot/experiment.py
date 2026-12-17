"""Keep each grid tied to its own frozen candidates and scoring method."""

import hashlib
import json
import math
from pathlib import Path

from pilot import config as C


def fingerprint(sets: dict) -> str:
    payload = json.dumps(sets, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_sets(sets: dict, recommender: str) -> None:
    # The original checked-in sets predate the recommender field.
    if sets.get("recommender", "content") != recommender:
        raise ValueError("Candidate file belongs to a different recommender")
    for group in sets["sets"]:
        films = group["candidates"]
        if any(("als_score" in film) != (recommender == "als") for film in films):
            raise ValueError(f"Inconsistent candidate scores for {recommender}")
        if recommender == "als":
            if any(k not in film or not math.isfinite(film[k])
                   for film in films for k in ("content_score", "als_score")):
                raise ValueError("Invalid candidate score")
            if films != sorted(films, key=lambda f: (-f["als_score"], f["movie_id"])):
                raise ValueError("Incorrect ALS baseline order")


def save_sets(sets: dict) -> Path:
    recommender = sets.get("recommender", "content")
    validate_sets(sets, recommender)
    directory = C.results_dir(recommender)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "candidate_sets.json"
    has_runs = any((C.results_dir(recommender, protocol) / name).exists()
                   for protocol in C.PROTOCOLS for name in ("runs.jsonl", "determinism.jsonl"))
    if has_runs:
        if not path.exists() or fingerprint(load_sets(recommender)) != fingerprint(sets):
            raise RuntimeError(f"Existing {recommender} runs depend on different candidates. "
                               "Archive all dependent grids before preparing new candidates.")
        return path
    path.write_text(json.dumps(sets, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path


def load_sets(recommender: str = "content", *, create: bool = False) -> dict:
    path = C.results_dir(recommender) / "candidate_sets.json"
    if not path.exists():
        if not create:
            raise FileNotFoundError(f"Run python -m pilot.data --recommender {recommender} first")
        from pilot.data import prepare

        save_sets(prepare(recommender=recommender))
    sets = json.loads(path.read_text(encoding="utf-8"))
    validate_sets(sets, recommender)
    return sets
