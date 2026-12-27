"""Explanation module (board frame 1): counterfactual lookup + Shapley over
agents; template text, no LLM.

Everything in an explanation is computed from rankings that were actually
produced, so it cannot "make up" a reason:
  * Borda points and each agent's rank for every recommended film;
  * Shapley value of each agent for the joint top-10 (decision.agent_shapley);
  * leave-one-agent-out counterfactuals (which films would enter / leave);
  * Shapley over persona attributes: how much of an agent's distance from the
    Reference agent comes from each of its persona sentences. This uses the
    counterfactual runs in which only some of those sentences were flipped
    (e.g. Hidden-Gem = niche + different; flip_niche and flip_different are the
    single flips), so it needs no extra model calls.
"""

from pilot import config as C
from pilot.decision import agent_shapley, borda, leave_one_out, shapley
from pilot.metrics import mean_pop_pct, rbo
from pilot.personas import differing_slots

CLAIM_THRESHOLD = 0.10  # an explanation "claims" a sentence when its part of 1 - RBO is at least this
SLOT_LABEL = {
    "niche": "popularity sentence (mainstream -> niche)",
    "narrow": "breadth sentence (broad -> narrow)",
    "novelty": "novelty sentence (similar -> different)",
    "colour": "colour sentence (placebo)",
}


def condition_with_flips(flipped: frozenset) -> str | None:
    """Name of the condition = Reference with exactly these slots flipped."""
    for name, spec in C.CONDITIONS.items():
        if isinstance(spec, dict) and {s for s in C.SLOTS if spec[s] != C.REFERENCE[s]} == set(flipped):
            return name
    return None


def attribute_shapley(lists: dict[str, list], target: str, metric) -> dict:
    """Split metric(reference list, target list) over the target's flipped sentences."""
    slots = differing_slots("reference", target)

    def value(s):
        if not s:
            return 0.0
        return metric(lists["reference"], lists[condition_with_flips(s)])

    return shapley(slots, value)


def disagreement(a, b):
    return 1 - rbo(a, b)


def flip_back(lists: dict[str, list], expl: dict) -> list[dict]:
    """Undo one of an agent's flipped sentences: does its list move back toward the Reference?

    That run exists in the grid. `claimed` = the explanation gives the sentence a part of at
    least CLAIM_THRESHOLD of the distance, so undoing it should matter.
    """
    rows = []
    for agent, split in expl["attribute_shapley"].items():
        flipped = differing_slots("reference", agent)
        for slot in flipped:
            undone = lists[condition_with_flips(frozenset(flipped) - {slot})]
            rows.append({"agent": C.DEMO_AGENTS[agent], "undo": slot,
                         "closer": disagreement(lists["reference"], undone) < disagreement(lists["reference"], lists[agent]),
                         "claimed": split["disagreement_shapley"][slot] >= CLAIM_THRESHOLD})
    return rows


def explain_cell(lists: dict[str, list], films: dict, k: int = 10) -> dict:
    """Decision + explanation for one run cell (one candidate set, order, wording)."""
    score_key = "als_score" if any("als_score" in f for f in films.values()) else "content_score"
    tie = {m: f[score_key] for m, f in films.items()}
    agents = {a: lists[a] for a in C.DEMO_AGENTS}
    table = borda(agents, tie, k)
    pop = lambda a, b: mean_pop_pct(b, films) - mean_pop_pct(a, films)  # noqa: E731
    attr = {}
    for agent in C.DEMO_AGENTS:
        if agent == "reference":
            continue
        attr[agent] = {
            "disagreement": disagreement(lists["reference"], lists[agent]),
            "disagreement_shapley": attribute_shapley(lists, agent, disagreement),
            "pop_shift": pop(lists["reference"], lists[agent]),
            "pop_shift_shapley": attribute_shapley(lists, agent, pop),
        }
    return {
        "tie_break": score_key,
        "agent_lists": agents,
        "borda": table,
        "joint_top10": [r["movie_id"] for r in table[:k]],
        "alternatives": [r["movie_id"] for r in table[k : k + 3]],
        "agent_shapley": agent_shapley(agents, tie, k),
        "leave_one_out": leave_one_out(agents, tie, k),
        "attribute_shapley": attr,
    }


def render_text(expl: dict, films: dict) -> str:
    """The text the user sees (board frame 3). Pure template, no LLM."""
    name = C.DEMO_AGENTS
    title = lambda m: films[m]["title"]  # noqa: E731
    lines = ["Your top 10, combined from 4 taste agents by Borda count:"]
    for i, row in enumerate(expl["borda"][:10], start=1):
        ranks = ", ".join(f"{name[a]} #{r}" for a, r in row["ranks"].items())
        lines.append(f"{i:>2}. {title(row['movie_id'])} - {row['points']} points ({ranks})")
    lines.append("Close alternatives: " + "; ".join(title(m) for m in expl["alternatives"]))
    if expl.get("tie_break") == "als_score":
        lines.append("Equal Borda totals go to the higher ALS score, then the lower movie ID.")
    lines.append("")
    lines.append("Why this list:")
    shap = expl["agent_shapley"]
    lines.append("- Share of the top 10 owed to each agent (Shapley): "
                 + ", ".join(f"{name[a]} {v:.2f}" for a, v in sorted(shap.items(), key=lambda x: -x[1])))
    for agent, change in expl["leave_one_out"].items():
        if change["removed"]:
            lines.append(
                f"- Without the {name[agent]}: "
                + ", ".join(title(m) for m in change["removed"]) + " would leave the list, "
                + ", ".join(title(m) for m in change["added"]) + " would come in."
            )
        else:
            lines.append(f"- Without the {name[agent]}: the top 10 would not change.")
    for agent, a in expl["attribute_shapley"].items():
        parts = ", ".join(f"{v:.2f} from its {SLOT_LABEL[s]}" for s, v in a["disagreement_shapley"].items())
        lines.append(
            f"- The {name[agent]}'s list differs from the Reference list by {a['disagreement']:.2f} "
            f"(1 - RBO): {parts}. Its films are {abs(a['pop_shift']):.1f} percentile points "
            f"{'less' if a['pop_shift'] < 0 else 'more'} popular."
        )
    return "\n".join(lines)
