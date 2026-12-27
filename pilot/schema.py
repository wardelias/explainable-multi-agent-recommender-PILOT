"""Output contract of an agent (board: "Validator (Pydantic)" + JSON format).

    class AgentOutput(BaseModel):
        ranking: conlist(str, min_length=10, max_length=10)  # IDs, unique, in the candidate set
        rationale: str
        key_trait: Literal["niche", "narrow", "novelty", "colour", "none"]

Two layers enforce it:
  1. constrained decoding (Outlines) with the JSON schema below: the model can
     only emit candidate IDs, exactly 10 of them, and one of the 5 key traits;
  2. the Pydantic model checks what a JSON schema cannot: the 10 IDs are unique.
If layer 2 fails, the agent gets the error message back and tries again
(up to 2 retries, still at temperature 0).
"""

import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

from pilot import config as C

TOP_K = 10


class AgentOutput(BaseModel):
    ranking: list[str] = Field(min_length=TOP_K, max_length=TOP_K)
    rationale: str
    key_trait: Literal["niche", "narrow", "novelty", "colour", "none"]

    @field_validator("ranking")
    @classmethod
    def ids_valid_and_unique(cls, ranking: list[str], info: ValidationInfo) -> list[str]:
        allowed = (info.context or {}).get("allowed_ids")
        if allowed is not None:
            unknown = [x for x in ranking if x not in allowed]
            if unknown:
                raise ValueError(f"unknown IDs {unknown}; use only IDs from the candidate list")
        repeated = sorted({x for x in ranking if ranking.count(x) > 1})
        if repeated:
            raise ValueError(f"IDs used more than once: {repeated}; use each ID once")
        return ranking


def json_schema(ids: list[str], rationale_chars: int = C.RATIONALE_MAX_CHARS) -> dict:
    return {
        "type": "object",
        "properties": {
            "ranking": {
                "type": "array",
                "items": {"type": "string", "enum": ids},
                "minItems": TOP_K,
                "maxItems": TOP_K,
            },
            "rationale": {"type": "string", "maxLength": rationale_chars},
            "key_trait": {"type": "string", "enum": list(C.KEY_TRAITS)},
        },
        "required": ["ranking", "rationale", "key_trait"],  # ranking first, rationale after
        "additionalProperties": False,
    }


def validate(text: str, ids: list[str]) -> tuple[AgentOutput | None, str | None]:
    """Return (output, None) if valid, else (None, a short error message for the retry)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None, "the answer contained no JSON object"
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        return None, f"the JSON could not be parsed ({e.msg})"
    try:
        return AgentOutput.model_validate(data, context={"allowed_ids": set(ids)}), None
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        return None, f"{where}: {first['msg']}"
