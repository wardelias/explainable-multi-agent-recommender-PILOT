"""Persona builder (board frame 1): fixed template, 3 attribute sentences + 1 placebo,
first person, matched length.

A persona is nothing but the list of sentences in the "My taste" block. All
agents share the model, system prompt, history, candidates and task text; the
sentences are the only thing that differs between them.
"""

from pilot import config as C


def taste_sentences(condition: str) -> list[str] | None:
    """The sentences of the taste block for one condition (None = no block at all)."""
    spec = C.CONDITIONS[condition]
    if spec is None:
        return None
    if spec == "neutral":
        return list(C.NEUTRAL_SENTENCES)
    return [C.ATTRIBUTES[slot][spec[slot]] for slot in C.SLOTS]


def levels(condition: str) -> dict | None:
    """Attribute levels of a condition, e.g. {'niche': 'mainstream', ...}; None for controls."""
    spec = C.CONDITIONS[condition]
    return dict(spec) if isinstance(spec, dict) else None


def differing_slots(cond_a: str, cond_b: str) -> list[str]:
    a, b = levels(cond_a), levels(cond_b)
    if a is None or b is None:
        raise ValueError("controls have no attribute levels")
    return [s for s in C.SLOTS if a[s] != b[s]]
