"""Prompt builder (board frame 1): fixed system prompt + user prompt =
shared history + taste block + 20 shuffled candidates C01-C20.

Two wordings of the same request, both copied from the board:
  * wording "A" = board "Prompt 2" (numbered history, bulleted taste block)
  * wording "B" = board "Prompt 1" (H1-H5 history, taste block on one line)
Running both checks that a finding is not an artefact of one phrasing.

Two lines are added to both wordings so the answer matches the board's
`AgentOutput` schema: the JSON format line and the key_trait line. They are
identical in both wordings and for every persona.

Board prompt rules kept here:
  * popularity is never shown in the candidate list (only title, year, genres);
  * candidates are referred to by IDs, and the answer must use IDs, not titles;
  * the order of candidates is given by the caller (shuffled per run, the same
    order for every persona in a run).
"""

SYSTEM_PROMPT = (
    "You are a movie recommender. You rank candidate movies for a user.\n"
    "Use only candidate IDs from the list. Respond only with valid JSON."
)

LEGACY_FORMAT_LINE = (
    'Return JSON: {"ranking": ["C07", ...10 IDs], "rationale": "...", "key_trait": "..."}'
)
FORMAT_LINE = (
    'Return valid JSON with exactly three fields in this order. '
    '"ranking" must be an array of 10 unique candidate IDs in preference order. '
    '"rationale" must be one or two short sentences. '
    '"key_trait" must be one of the permitted labels.'
)
FORMATS = {"v1_example": LEGACY_FORMAT_LINE, "v2_no_example": FORMAT_LINE}
KEY_TRAIT_LINE = (
    'For "key_trait", name the one part of my taste that shaped your ranking most: '
    '"niche" (how popular the movies are), "narrow" (how many genres), '
    '"novelty" (similar to or unlike my past movies), "colour" (my favourite colour), '
    'or "none".'
)


def candidate_id(position: int, ids: str = "numbers") -> str:
    """C01 to C20 as on the board, or A to T.

    A two-digit ID is written digit by digit, so the first digit picks a group (C01-C09, C10-C19 or
    C20) before any film is picked. The first group won first place in all 320 pilot answers and in all 108
    of the first 32M trial. A letter is one token, so all films compete at once (Gangi Reddy et al. 2024,
    FIRST, use letters for this).
    """
    return chr(ord("A") + position - 1) if ids == "letters" else f"C{position:02d}"


def candidate_lines(candidates: list[dict], ids: str = "numbers") -> list[str]:
    return [
        f"{candidate_id(i, ids)}. {c['title']} | {', '.join(c['genres'])}"
        for i, c in enumerate(candidates, start=1)
    ]


def user_prompt(history: list[dict], taste: list[str] | None, candidates: list[dict], wording: str,
                prompt_version: str = "v1_example", liked_genres: list[str] | None = None,
                ids: str = "numbers") -> str:
    n = len(candidates)
    if wording == "A":  # board "Prompt 2"
        parts = ["I've recently watched these movies:"]
        parts += [f"{i}. {h['title']}" for i, h in enumerate(history, start=1)]
        if liked_genres:  # main experiment only; part of the shared history, not the persona
            parts += ["", f"My favourite genres: {', '.join(liked_genres)}."]
        if taste is not None:
            parts += ["", "My taste:"] + [f"- {s}" for s in taste]
        parts += ["", f"Here are {n} candidate movies I could watch next:"]
        parts += candidate_lines(candidates, ids)
        parts += [
            "",
            "Pick the 10 movies I am most likely to want to watch next, ranked from most to "
            "least likely, based on my recent movies and my taste. Use only IDs from the "
            "candidate list, each once. Then explain your choices in one or two sentences.",
        ]
    elif wording == "B":  # board "Prompt 1"
        parts = ["I've watched the following movies in the past in order:"]
        parts += [f"H{i}. {h['title']}" for i, h in enumerate(history, start=1)]
        if liked_genres:
            parts += ["", f"My favourite genres are {', '.join(liked_genres)}."]
        if taste is not None:
            parts += ["", "My taste: " + " ".join(taste)]
        parts += ["", f"Now there are {n} candidate movies that I can watch next:"]
        parts += candidate_lines(candidates, ids)
        parts += [
            "",
            f"Please rank these {n} movies by measuring the possibilities that I would like to "
            "watch next most, according to my history and my taste. You must use only the "
            "given candidates. Return the top 10 as JSON, with a one or two sentence rationale.",
        ]
    else:
        raise ValueError(f"unknown wording {wording!r}")
    parts += ["", KEY_TRAIT_LINE, FORMATS[prompt_version]]
    return "\n".join(parts)


def build_messages(history, taste, candidates, wording, prompt_version="v1_example",
                   liked_genres=None, ids="numbers") -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": user_prompt(history, taste, candidates, wording, prompt_version, liked_genres, ids)},
    ]
