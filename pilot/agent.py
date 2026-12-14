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


def shuffled_order(n: int, set_idx: int, order_idx: int) -> list[int]:
    """Candidate order for one run. Fixed seed per (set, order): every persona and
    both wordings see exactly the same order."""
    rng = np.random.default_rng(C.ORDER_SEED + 100 * set_idx + order_idx)
    return rng.permutation(n).tolist()


def make_request(condition: str, cset: dict, set_idx: int, order_idx: int, wording: str) -> dict:
    order = shuffled_order(len(cset["candidates"]), set_idx, order_idx)
    shown = [cset["candidates"][i] for i in order]
    ids = [candidate_id(i) for i in range(1, len(shown) + 1)]
    return {
        "messages": build_messages(cset["history"], taste_sentences(condition), shown, wording),
        "ids": ids,
        "id_to_movie": {cid: c["movie_id"] for cid, c in zip(ids, shown)},
        "order": [c["movie_id"] for c in shown],
    }


def rank(llm, messages: list[dict], ids: list[str], max_retries: int = C.MAX_RETRIES) -> dict:
    """Ask the model, validate, and retry with the error message (temperature 0)."""
    schema = json_schema(ids)
    convo = list(messages)
    attempts = []
    for _ in range(max_retries + 1):
        out = llm.generate(convo, schema=schema, max_new_tokens=C.MAX_NEW_TOKENS)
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
