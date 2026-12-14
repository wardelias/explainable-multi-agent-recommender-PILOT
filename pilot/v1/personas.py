"""The two personas and the prompt each agent receives.

Both personas use the SAME fixed template. Only one sentence differs: the
"mainstream" attribute. The two versions of that sentence have the same
structure and almost the same length, so the only thing that changes between
the personas is the meaning of that one attribute.
"""

import pandas as pd

PERSONA_TEMPLATE = "You are a movie fan. You enjoy many different genres. {taste}"

MAINSTREAM_LEVELS = {
    "mainstream": "You mostly watch popular, well-known movies that most people have seen.",
    "niche": "You mostly watch obscure, little-known movies that few people have seen.",
}

SYSTEM_PROMPT = (
    "You are a movie recommendation agent with a personal taste profile. "
    "You always answer with a single JSON object and nothing else."
)

USER_PROMPT_TEMPLATE = """Your taste profile:
{persona}

Candidate movies (id | title (year) | genres):
{candidates}

Choose the 10 movies from this list that best match your taste profile, ranked from best match to worst.
Answer with JSON only, in exactly this format:
{{"top10": [10 movie ids from the list above], "reason": "<one sentence explaining your choice>"}}"""


def persona_text(level: str) -> str:
    return PERSONA_TEMPLATE.format(taste=MAINSTREAM_LEVELS[level])


def build_messages(level: str, candidates_in_order: pd.DataFrame) -> list[dict]:
    """Chat messages for one agent call. Candidates are listed in the given (shuffled) order."""
    lines = [
        f"{row.movie_id} | {row.title} | {row.genres}"
        for row in candidates_in_order.itertuples()
    ]
    user = USER_PROMPT_TEMPLATE.format(persona=persona_text(level), candidates="\n".join(lines))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
