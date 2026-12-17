"""Every fixed choice of the board-aligned pilot, in one place.

The Miro board (frame "Experiment") lists what is held fixed and what is varied.
This file is that list in code, so a reader can check the design without
reading the rest of the package.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw" / "ml-1m"
CACHE_DIR = ROOT / ".cache"  # embeddings; git-ignored
OUT_DIR = ROOT / "results" / "pilot"


PROTOCOLS = {
    "original": ("random_v1", "v1_example"),
    "balanced": ("cyclic_v2", "v2_no_example"),
    "format-only": ("random_v1", "v2_no_example"),
}


def protocol_tags(protocol: str) -> dict:
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol: {protocol!r}")
    order, prompt = PROTOCOLS[protocol]
    return dict(protocol=protocol, order_strategy=order, prompt_version=prompt,
                order_seed=ORDER_SEED, n_orders=N_ORDERS)


def results_dir(recommender: str, protocol: str = "original") -> Path:
    """Each grid has its own logs. The original directory owns the frozen candidates."""
    if recommender not in ("content", "als"):
        raise ValueError(f"unknown recommender: {recommender!r}")
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol: {protocol!r}")
    base = OUT_DIR if recommender == "content" else OUT_DIR.with_name("pilot_als")
    return base if protocol == "original" else base.with_name(base.name + "_" + protocol.replace("-", "_"))


def add_recommender_arg(parser) -> None:
    parser.add_argument("--recommender", choices=("content", "als"), default="content",
                        help="content uses results/pilot, als uses results/pilot_als")


def add_grid_args(parser) -> None:
    add_recommender_arg(parser)
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), default="original",
                        help="original = saved pilot, balanced = rotations + no example, "
                             "format-only = original orders + no example")


# ---------------------------------------------------------------- model
# Board: "vLLM Qwen3.5-9B ... (4B for dev)". The pilot is the dev setting,
# run with plain transformers on CPU. Same model for every agent.
MODEL_ID = "Qwen/Qwen3.5-4B"
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"  # "film embeddings"
MAX_NEW_TOKENS = 200
RATIONALE_MAX_CHARS = 200  # "one or two sentences"; also keeps CPU calls short
MAX_RETRIES = 2  # validator: "retry up to 2 times"

# ---------------------------------------------------------------- data
# Both pilot recommenders use MovieLens 1M and the same sampling protocol.
MIN_RATINGS = 20  # a candidate must have at least this many ratings
POPULAR_PCT = 90.0  # popularity percentile >= 90  -> "popular"
LONG_TAIL_PCT = 50.0  # popularity percentile <= 50 -> "long tail"
N_POPULAR = 10
N_LONG_TAIL = 10
STRATA_TOP_K = 150  # sample from the top 150 by the chosen recommender
HISTORY_LEN = 5  # board: "3-5 items, mixed popularity, shared"
HISTORY_MIN_RATING = 4
SEED_USER_MIN_RATINGS = 50
SEED_USER_MAX_RATINGS = 300
N_CANDIDATE_SETS = 2  # one candidate set per seed user
DATA_SEED = 7

# Implicit-feedback ALS. A sparse entry is already the total confidence.
ALS_FACTORS = 64
ALS_ITERATIONS = 15
ALS_REGULARIZATION = 0.1
ALS_CONFIDENCE = 10.0
ALS_SEED = 42

# ---------------------------------------------------------------- run grid
N_ORDERS = 4  # shuffled candidate orders per set (same order for every persona)
WORDINGS = ("A", "B")  # A = board "Prompt 2", B = board "Prompt 1"
ORDER_SEED = 1000

# ---------------------------------------------------------------- personas
# Board attribute table (first person, as in the walk-through frame).
# Slot names are the key_trait labels the agent can report.
ATTRIBUTES = {
    "niche": {
        "mainstream": "I mostly watch well-known, widely popular films.",
        "niche": "I mostly watch little-known, rarely seen films.",
    },
