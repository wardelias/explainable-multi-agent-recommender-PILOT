"""An agent = the shared model + one persona. It re-ranks the candidates on its own.

Agents never see each other's answers (the brief: each agent re-ranks
independently, and a transparent rule in code combines the lists). That is
what lets a change in a list be blamed on one persona attribute, and what
makes the Shapley values over agents well defined.
"""

import numpy as np

from pilot import config as C
from pilot.personas import taste_sentences
from pilot.prompts import build_messages, candidate_id
from pilot.schema import json_schema, validate


def shuffled_order(n: int, set_idx: int, order_idx: int, strategy: str = "random_v1",
                   *, n_orders: int | None = None) -> list[int]:
    """All personas and both wordings see the same order for a given cell."""
    count = C.N_ORDERS if n_orders is None else n_orders
    if not 0 <= order_idx < count or set_idx < 0 or n < 1:
        raise ValueError("Invalid set or order index or candidate count")
    seed = C.ORDER_SEED + 100 * set_idx
    if strategy == "random_v1":
        return np.random.default_rng(seed + order_idx).permutation(n).tolist()
    if strategy != "cyclic_v2":
        raise ValueError(f"Unknown order strategy {strategy!r}")
    if n % count:
        raise ValueError("cyclic_v2 needs equal size position groups")
    base = np.random.default_rng(seed).permutation(n).tolist()
    shift = order_idx * (n // count)
    return base[shift:] + base[:shift]


def make_request(condition: str, cset: dict, set_idx: int, order_idx: int, wording: str,
                 protocol: str = "original") -> dict:
    tags = C.protocol_tags(protocol)
    order = shuffled_order(len(cset["candidates"]), set_idx, order_idx, tags["order_strategy"])
    shown = [cset["candidates"][i] for i in order]
    ids = [candidate_id(i) for i in range(1, len(shown) + 1)]
    return {
        "messages": build_messages(cset["history"], taste_sentences(condition), shown, wording,
                                   tags["prompt_version"]),
        "ids": ids,
        "id_to_movie": {cid: c["movie_id"] for cid, c in zip(ids, shown)},
        "order": [c["movie_id"] for c in shown],
    }


def rank(llm, messages: list[dict], ids: list[str], max_retries: int = C.MAX_RETRIES,
         rationale_chars: int = C.RATIONALE_MAX_CHARS, max_new_tokens: int = C.MAX_NEW_TOKENS) -> dict:
    """Ask the model, validate, and retry with the error message (temperature 0)."""
    schema = json_schema(ids, rationale_chars)
    convo = list(messages)
    attempts = []
    for _ in range(max_retries + 1):
        out = llm.generate(convo, schema=schema, max_new_tokens=max_new_tokens)
        parsed, error = validate(out["text"], ids)
        attempts.append({**out, "error": error})
        if parsed is not None:
            return {"valid": True, "output": parsed.model_dump(), "attempts": attempts}
        convo = convo + [
            {"role": "assistant", "content": out["text"]},
            {"role": "user", "content": f"That answer is not valid: {error}. "
                                        "Answer again in the same JSON format."},
        ]
    return {"valid": False, "output": None, "attempts": attempts}
