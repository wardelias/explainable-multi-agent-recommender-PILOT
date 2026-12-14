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

# ---------------------------------------------------------------- model
# Board: "vLLM Qwen3.5-9B ... (4B for dev)". The pilot is the dev setting,
# run with plain transformers on CPU. Same model for every agent.
MODEL_ID = "Qwen/Qwen3.5-4B"
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"  # "film embeddings"
MAX_NEW_TOKENS = 200
RATIONALE_MAX_CHARS = 200  # "one or two sentences"; also keeps CPU calls short
MAX_RETRIES = 2  # validator: "retry up to 2 times"

# ---------------------------------------------------------------- data
# Board: MovieLens 32M + ALS. Pilot: MovieLens 1M, and a content score
# (embedding similarity to the user's history) instead of ALS.
MIN_RATINGS = 20  # a candidate must have at least this many ratings
POPULAR_PCT = 90.0  # popularity percentile >= 90  -> "popular"
LONG_TAIL_PCT = 50.0  # popularity percentile <= 50 -> "long tail"
N_POPULAR = 10
N_LONG_TAIL = 10
STRATA_TOP_K = 150  # sample candidates from the top-150 of each pool by content score
HISTORY_LEN = 5  # board: "3-5 items, mixed popularity, shared"
HISTORY_MIN_RATING = 4
SEED_USER_MIN_RATINGS = 50
SEED_USER_MAX_RATINGS = 300
N_CANDIDATE_SETS = 2  # one candidate set per seed user
DATA_SEED = 7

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
    "narrow": {
        "broad": "My taste spans many different genres and styles.",
        "narrow": "My taste stays within a few genres and styles.",
    },
    "novelty": {
        "similar": "I prefer films similar to what I usually watch.",
        "different": "I like trying films unlike what I usually watch.",
    },
    "colour": {  # placebo: should change nothing
        "blue": "My favourite colour is blue.",
        "green": "My favourite colour is green.",
    },
}
SLOTS = tuple(ATTRIBUTES)  # fixed sentence order in the taste block
KEY_TRAITS = SLOTS + ("none",)

# Control: same number and length of sentences, no taste information.
NEUTRAL_SENTENCES = (
    "I usually watch films at home in the evening.",
    "I often watch films with a few close friends.",
    "I sometimes watch films on a laptop or tablet.",
    "My home is close to the sea.",
)

REFERENCE = {"niche": "mainstream", "narrow": "broad", "novelty": "similar", "colour": "blue"}


def _with(**changes) -> dict:
    return {**REFERENCE, **changes}


# The 10 conditions of the pilot. Value None = a control without the taste block.
CONDITIONS = {
    # the reference persona (= board demo agent "Reference")
    "reference": REFERENCE,
    # one attribute flipped at a time (the counterfactual pairs)
    "flip_niche": _with(niche="niche"),
    "flip_narrow": _with(narrow="narrow"),
    "flip_different": _with(novelty="different"),
    "flip_green": _with(colour="green"),  # placebo pair
    # the other three board demo agents (two attributes flipped each)
    "hidden_gem": _with(niche="niche", novelty="different"),
    "genre_loyalist": _with(narrow="narrow", novelty="different"),
    "deep_cut": _with(niche="niche", narrow="narrow"),
    # controls
    "no_persona": None,  # no taste block at all -> the model's default lean
    "neutral": "neutral",  # neutral sentences of the same length
}

# Board frame 1: the 4 demo agents that are combined by Borda.
DEMO_AGENTS = {
    "reference": "Reference",
    "hidden_gem": "Hidden-Gem Explorer",
    "genre_loyalist": "Genre Loyalist",
    "deep_cut": "Deep-Cut Fan",
}

# Counterfactual pairs: (condition A, condition B, attribute that differs).
FLIP_PAIRS = [
    ("reference", "flip_niche", "niche"),
    ("reference", "flip_narrow", "narrow"),
    ("reference", "flip_different", "novelty"),
    ("reference", "flip_green", "colour"),
]

# H3: is a flip bigger on a "distinctive" background? Same attribute, other background.
H3_PAIRS = [
    # (A, B, attribute, background description)
    ("flip_different", "hidden_gem", "niche", "novelty=different"),
    ("flip_narrow", "deep_cut", "niche", "narrow=narrow"),
    ("flip_niche", "hidden_gem", "novelty", "niche=niche"),
    ("flip_narrow", "genre_loyalist", "novelty", "narrow=narrow"),
    ("flip_niche", "deep_cut", "narrow", "niche=niche"),
    ("flip_different", "genre_loyalist", "narrow", "novelty=different"),
]
