"""Check the model's answer: is it valid JSON, with exactly 10 distinct ids from the candidate list?"""

import json

from pydantic import BaseModel, ValidationError


class AgentOutput(BaseModel):
    """The JSON schema every agent answer must follow."""

    top10: list[int]
    reason: str


def parse_output(text: str, candidate_ids: set[int]) -> tuple[AgentOutput | None, str | None]:
    """Return (output, None) if the answer is usable, else (None, error message)."""
    # Small models often wrap JSON in ```json fences or add a sentence around it:
    # take everything from the first "{" to the last "}".
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None, "no JSON object found"
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as err:
        return None, f"invalid JSON: {err}"
    try:
        output = AgentOutput.model_validate(data)
    except ValidationError as err:
        return None, f"wrong schema: {err.errors()[0]['msg']}"

    ids = output.top10
    if len(ids) != 10:
        return None, f"expected 10 ids, got {len(ids)}"
    if len(set(ids)) != 10:
        return None, "duplicate ids"
    unknown = [i for i in ids if i not in candidate_ids]
    if unknown:
        return None, f"ids not in the candidate list: {unknown}"
    return output, None
