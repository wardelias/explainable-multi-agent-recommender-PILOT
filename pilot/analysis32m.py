"""Analysis of the MovieLens 32M runs.

    python -m pilot.analysis32m experiment    # ten users  -> results/main_ml32m/experiment_summary.md
    python -m pilot.analysis32m trial3        # trial user -> results/main_ml32m/trial3_summary.md

It also writes experiment_counterfactuals.csv, the board's counterfactual table: one row for every
two lists that differ in one sentence only ("flip X, and the result changes by Y").

This file was written before any 32M answer existed, so its tests were not chosen after
looking at results. Two things were added after the first two trials, and before the experiment,
because first place always went to a film near the top of the shown list: section 10 now counts by
quarter of the list, and section 2 repeats its test with 1 - Jaccard, which asks only which ten
films are chosen and not in what order.
It follows the board (frame 2, and the proposals of the pilot in frame 4)
and the approach report, with one rule added by PILOT_REVIEW.md: the user is the unit. Each
number is first averaged inside a user, over the eight backgrounds (the other three sentences),
the wordings and the candidate orders. Tests and intervals then use one value per user:
  * p-values: exact paired permutation test over users (sign flips), Holm-corrected inside each table;
  * intervals: 95% bootstrap, resampling users.
With only the trial user there is nothing to test, so the report gives descriptions only.

Two yardsticks, never mixed. Two lists shown at different film orders are compared with one
persona at the same two orders (order noise). Two lists shown at the same order are compared
with the placebo at that order: changing any sentence, even the favourite colour, moves a list.
"""

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from pilot import config as C
from pilot import run32m
from pilot.analysis import TOST_MARGIN, _json_ready, holm, tost
from pilot.decision import joint_top
from pilot.explain import explain_cell, flip_back
from pilot.metrics import dist_from_history, genre_spread, jaccard, mean_pop_pct, rbo
from pilot.prompts import candidate_id

SEED = 2024
N_BOOT = 10_000
CODES = ["".join(bits) for bits in itertools.product("01", repeat=len(C.SLOTS))]  # '0000' = Reference
REAL = C.SLOTS[:3]  # without the placebo
NAMES = {"niche": "Popularity", "narrow": "Genres", "novelty": "New things", "colour": "Favourite colour (placebo)"}
# What each sentence should move: the measure, its direction, and decimals to print.
MEASURES = {"niche": ("popularity percentile", mean_pop_pct, -1, 1),
            "narrow": ("distinct genres", genre_spread, -1, 2),
            "novelty": ("distance from history", dist_from_history, +1, 3)}
OUTCOMES = ["films_kept", "jaccard", "distance", *(f"change_{s}" for s in MEASURES)]


def code_of(record: dict) -> str:
    """'0000' to '1111' for personas (1 = flipped from the Reference), else the control's name."""
    if record["levels"] is None:
        return record["condition"]
    return "".join("0" if record["levels"][s] == C.REFERENCE[s] else "1" for s in C.SLOTS)


# What the explanation module needs: the four demo agents and the single flips, under their pilot names.
EXPLAINED = {code_of({"levels": spec}): name for name, spec in C.CONDITIONS.items()
             if isinstance(spec, dict) and spec["colour"] == C.REFERENCE["colour"]}
PERSONAS = {code_of({"levels": spec}): name for name, spec in run32m.CONDITIONS.items() if isinstance(spec, dict)}


def pairs_for(slot: int) -> list[tuple[str, str]]:
    """The eight persona pairs that differ in this sentence only."""
    return [(c, c[:slot] + "1" + c[slot + 1:]) for c in CODES if c[slot] == "0"]


def distance(a: list, b: list) -> float:
    return 1 - rbo(a, b)


def other_films(a: list, b: list) -> float:
    return 1 - jaccard(a, b)


def counterfactuals(lists: dict, films: list) -> pd.DataFrame:
    """The board's counterfactual table: all pairs of lists that differ in one sentence, same film order."""
    rows = []
    for (user, order, wording), cell in sorted(lists.items()):
        for i, slot in enumerate(C.SLOTS):
            for a, b in pairs_for(i):
                if a in cell and b in cell:
                    before, after = cell[a], cell[b]
                    rows.append({"user": user, "order": order, "wording": wording, "code": a, "flip": slot,
                                 "films_kept": len(set(before) & set(after)), "jaccard": jaccard(before, after),
                                 "distance": distance(before, after),
                                 **{f"change_{s}": m[1](after, films[user]) - m[1](before, films[user])
                                    for s, m in MEASURES.items()}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ one value per user
def user_means(lists: dict, value) -> np.ndarray:
    """value(cells of one user) for every user, in user order. Users without data give nan."""
    users = sorted({s for s, _, _ in lists})
    return np.array([value({k[1:]: v for k, v in lists.items() if k[0] == u}, u) for u in users], dtype=float)


def mean(values) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def beyond_order(slot: int, backgrounds=None, gap=distance):
    """Between-personas distance minus same-persona distance, both across two film orders."""
    def value(cells, _):
        out = []
        for w in sorted({w for _, w in cells}):
            orders = sorted(o for o, w2 in cells if w2 == w)
            for a, b in backgrounds or pairs_for(slot):
                for i, j in itertools.combinations(orders, 2):
                    x, y = cells[i, w], cells[j, w]
                    if all(c in cell for c in (a, b) for cell in (x, y)):
                        out.append((gap(x[a], y[b]) + gap(x[b], y[a]) - gap(x[a], y[a]) - gap(x[b], y[b])) / 2)
        return mean(out)
    return value


# ------------------------------------------------------------------ tests over users
def sign_flip_p(values: np.ndarray, two_sided: bool = False) -> float:
    """Exact p for 'the mean is above 0', flipping the sign of whole users."""
    values = np.asarray(values, dtype=float)
    if len(values) < 5 or np.isnan(values).any():  # with 4 users the smallest possible p is 0.0625
        return float("nan")
    signs = np.array(list(itertools.product((1, -1), repeat=len(values))))
    null, seen = (signs * values).mean(axis=1), values.mean()
    if two_sided:
        null, seen = np.abs(null), abs(seen)
    return float(np.mean(null >= seen - 1e-12))


def interval(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=float)
    if len(values) < 5 or np.isnan(values).any():
        return [float("nan")] * 2
    draws = np.random.default_rng(SEED).choice(values, size=(N_BOOT, len(values))).mean(axis=1)
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def equivalence_p(values: np.ndarray) -> float:
    """tost() with the same minimum of five users. Without any spread between users the answer is certain."""
    if len(values) < 5 or np.isnan(values).any():
        return float("nan")
    if np.ptp(values) < 1e-12:
        return float(abs(values.mean()) >= TOST_MARGIN)
    return tost(values, TOST_MARGIN)


def summary(values: np.ndarray) -> dict:
    return {"mean": float(np.mean(values)), "ci": interval(values), "per_user": [float(v) for v in values]}


def known(p: float, passed) -> bool | None:
    """The result of a check, or None when it could not be run."""
    return None if np.isnan(p) else bool(passed)


def add_holm(rows: dict) -> None:
    for key, p in holm({k: r["p"] for k, r in rows.items()}).items():
        rows[key]["p_holm"] = p


def regression(lists: dict, films: list) -> dict:
    """Partial eta squared of each sentence and each pair of sentences, for the three list measures.

    Board: "regression (how big each attribute's effect is)". One row per persona list, with user
    and wording as controls. Lists of one user are not independent, so this gives sizes, not tests.
    """
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    rows = pd.DataFrame([
        {**{s: int(bit) - 0.5 for s, bit in zip(C.SLOTS, code)}, "user": f"u{user}", "wording": w,
         **{f"y_{s}": m[1](ranking, films[user]) for s, m in MEASURES.items()}}
        for (user, _, w), cell in lists.items() for code, ranking in cell.items() if code in CODES])
    controls = "".join(f" + {c}" for c in ("user", "wording") if rows[c].nunique() > 1)
    out = {}
    for slot in MEASURES:
        table = anova_lm(smf.ols(f"y_{slot} ~ ({' + '.join(C.SLOTS)})**2{controls}", data=rows).fit(), typ=2)
        ss = table["sum_sq"]
        out[slot] = {term: float(ss[term] / (ss[term] + ss["Residual"])) for term in ss.index
                     if term not in ("Residual", "user", "wording")}
    return out


# ------------------------------------------------------------------ the analysis
def analyse(records: list[dict], sets: dict, run: str = "experiment", repeats: list[dict] = (), fp16: list[dict] = ()) -> dict:
    films = [{f["movie_id"]: f for f in s["candidates"]} for s in sets["sets"]]
    lists: dict = {}
    for r in records:
        if r["valid"]:
            lists.setdefault((r["set_idx"], r["order_idx"], r["wording"]), {})[code_of(r)] = r["ranking"]
    if not lists:
        raise SystemExit(f"No valid answers yet. Run python -m pilot.run32m {run} first.")
    users, n_orders = sorted({s for s, _, _ in lists}), run32m.RUNS[run].n_orders
    seconds = [r["seconds_total"] for r in records]
    limit = lambda r: r.get("rationale_chars", C.RATIONALE_MAX_CHARS)  # noqa: E731
    by_id = {r["run_id"]: r for r in records}
    out: dict = {"health": {
        "calls": len(records), "planned_calls": len(list(run32m.grid(sets, run))),
        "valid": sum(r["valid"] for r in records),
        "needed_retry": sum(r["n_attempts"] > 1 for r in records), "users": len(users),
        "median_s": float(np.median(seconds)), "p95_s": float(np.percentile(seconds, 95)),
        "models": sorted({r["model_id"] for r in records}),
        "hardware": sorted({r["hardware"] for r in records if r.get("hardware")}),
        "rationale_limit": sorted({limit(r) for r in records}),
        "rationales_at_limit": sum(len(r["rationale"] or "") >= limit(r) for r in records),
        "repeated": len(repeats), "repeated_same": sum(r["valid"] and r["ranking"] == by_id[r["run_id"]]["ranking"] for r in repeats)}}
    if fp16:  # the same questions with fp16 numbers instead of bf16
        pairs = [(r, by_id[r["run_id"]]) for r in fp16]
        both = [(a["ranking"], b["ranking"]) for a, b in pairs if a["valid"] and b["valid"]]
        out["health"]["float16"] = {
            "calls": len(pairs), "valid": sum(r["valid"] for r in fp16), "same": sum(a == b for a, b in both),
            "films_kept": mean(len(set(a) & set(b)) for a, b in both),
            "median_s": float(np.median([a["seconds_total"] for a, _ in pairs])),
            "median_s_before": float(np.median([b["seconds_total"] for _, b in pairs]))}

    table = counterfactuals(lists, films)
    if table.empty:
        raise SystemExit(f"Not enough answers yet. Finish at least the first {len(run32m.CONDITIONS)} calls.")
    out["counterfactuals"] = table

    def per_user(column: str, rows: pd.DataFrame) -> np.ndarray:
        return rows.groupby("user")[column].mean().reindex(users).to_numpy()

    flips = {slot: table[table.flip == slot] for slot in C.SLOTS}
    out["pairs"] = {slot: len(rows) for slot, rows in flips.items()}

    # Manipulation checks first: does each sentence do what it says?
    out["checks"] = {}
    for slot, (label, _, sign, _) in MEASURES.items():
        change = per_user(f"change_{slot}", flips[slot])
        out["checks"][slot] = {"measure": label, "expected": "down" if sign < 0 else "up", **summary(change),
                               "users_as_expected": int(np.sum(sign * change > 0)), "p": sign_flip_p(sign * change)}

    # H1, H2: does each sentence change the list more than reordering the films does?
    effects = {}
    for i, slot in enumerate(C.SLOTS):
        extra = user_means(lists, beyond_order(i))
        effects[slot] = {**summary(extra), "p": sign_flip_p(extra)}
    add_holm(effects)
    out["effects"] = effects
    out["films_only"] = {}
    for i, slot in enumerate(C.SLOTS):
        extra = user_means(lists, beyond_order(i, gap=other_films))
        out["films_only"][slot] = {**summary(extra), "p": sign_flip_p(extra)}
    add_holm(out["films_only"])
    out["placebo_equivalence_p"] = equivalence_p(np.array(effects["colour"]["per_user"]))
    same_persona = {u: [distance(lists[u, i, w][c], lists[u, j, w][c]) for w in C.WORDINGS
                        for i, j in itertools.combinations(range(n_orders), 2)
                        for c in CODES if c in lists.get((u, i, w), {}) and c in lists.get((u, j, w), {})] for u in users}
    out["order_noise"] = mean(mean(d) for d in same_persona.values())
    out["order_noise_pairs"] = sum(len(d) for d in same_persona.values())
    out["planned"] = {"pairs": 8 * len(C.WORDINGS) * n_orders * len(users),
                      "order_noise_pairs": 16 * len(C.WORDINGS) * math.comb(n_orders, 2) * len(users)}

    # ... and more than the placebo does, at the same film order?
    near = {slot: per_user("distance", rows) for slot, rows in flips.items()}
    out["over_placebo"] = {}
    for slot in REAL:
        gap = near[slot] - near["colour"]
        out["over_placebo"][slot] = {"distance": float(np.mean(near[slot])), **summary(gap), "p": sign_flip_p(gap)}
    add_holm(out["over_placebo"])
    for slot, row in out["over_placebo"].items():
        beats_both = effects[slot]["p_holm"] < 0.05 and row["p_holm"] < 0.05
        row["matters"] = (None if np.isnan(row["p_holm"]) else
                          "not followed" if out["checks"][slot]["p"] >= 0.05 else "yes" if beats_both else "no")

    # Is the finding the same in both prompt wordings, and how far apart are the two wordings themselves?
    out["wordings"] = {
        "extra_distance": {slot: {w: float(np.mean(user_means({k: v for k, v in lists.items() if k[2] == w}, beyond_order(i))))
                                  for w in sorted({w for _, _, w in lists})} for i, slot in enumerate(C.SLOTS)},
        "same_persona": mean(user_means(lists, lambda cells, _: mean(
            distance(cells[o, "A"][c], cells[o, "B"][c]) for o in range(n_orders)
            for c in CODES if c in cells.get((o, "A"), {}) and c in cells.get((o, "B"), {}))))}

    # What one flip does to a list, on average.
    out["flip_means"] = {slot: {c: float(np.mean(per_user(c, rows))) for c in OUTCOMES} for slot, rows in flips.items()}

    # H3: does the effect of one sentence depend on another one?
    out["interactions"] = {}
    for i, j in itertools.permutations(range(len(REAL)), 2):
        ordinary, distinctive = (user_means(lists, beyond_order(i, [p for p in pairs_for(i) if p[0][j] == bit])) for bit in "01")
        gap = distinctive - ordinary
        out["interactions"][f"{C.SLOTS[i]}|{C.SLOTS[j]}"] = {
            "ordinary": float(np.mean(ordinary)), "distinctive": float(np.mean(distinctive)),
            **summary(gap), "p": sign_flip_p(gap, two_sided=True)}
    add_holm(out["interactions"])

    # H3 as in the approach report: do agents with distinctive taste disagree more with each other, and with no persona?
    out["distinctive"] = {}
    for slot in ("niche", "narrow"):
        i = C.SLOTS.index(slot)
        others = table[table.flip != slot]
        level = others.code.str[i]
        spread = per_user("distance", others[level == "1"]) - per_user("distance", others[level == "0"])
        away = [user_means(lists, lambda cells, _, bit=bit: mean(
            distance(cell[c], cell["no_persona"]) for cell in cells.values() for c in CODES
            if c[i] == bit and c in cell and "no_persona" in cell)) for bit in "10"]
        out["distinctive"][slot] = {"between_agents": {**summary(spread), "p": sign_flip_p(spread)},
                                    "from_no_persona": {**summary(away[0] - away[1]), "p": sign_flip_p(away[0] - away[1])}}

    # H4: how popular are the lists by default, and how far apart are real users?
    pop = {name: float(np.mean(user_means(lists, lambda cells, u, keep=keep: mean(
        mean_pop_pct(v[c], films[u]) for v in cells.values() for c in v if keep(c)))))
        for name, keep in {"well-known personas": lambda c: c in CODES and c[0] == "0",
                           "little-known personas": lambda c: c in CODES and c[0] == "1",
                           "no persona": lambda c: c == "no_persona",
                           "neutral persona": lambda c: c == "neutral"}.items()}
    pop["all 20 candidates"] = mean(mean_pop_pct(list(films[u]), films[u]) for u in users)
    pop["recommender's own top 10"] = mean(mean_pop_pct(list(films[u])[:10], films[u]) for u in users)
    out["popularity"] = pop
    out["real_user_gap"] = sets["calibration"]["gap_Q4_minus_Q1"]

    # H5: is the trait an agent names the sentence that moves its list most?
    named = {u: [] for u in users}
    for r in records:
        cell, code = lists.get((r["set_idx"], r["order_idx"], r["wording"]), {}), code_of(r)
        flipped = {s: code[:i] + str(1 - int(code[i])) + code[i + 1:] for i, s in enumerate(C.SLOTS)} if code in CODES else {}
        if not r["valid"] or not flipped or any(c not in cell for c in flipped.values()):
            continue
        moved = {s: distance(r["ranking"], cell[c]) for s, c in flipped.items()}
        named[r["set_idx"]].append((r["key_trait"], max(moved, key=moved.get) if any(moved.values()) else "none"))
    says, drives = (Counter(pair[k] for pairs in named.values() for pair in pairs) for k in (0, 1))

    def above_chance(pairs) -> float:
        """Share of lists where the named trait is the mover, minus the share expected from how often each is named."""
        s, d = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
        return mean(a == b for a, b in pairs) - sum(s[k] * d[k] for k in C.KEY_TRAITS) / len(pairs) ** 2 if pairs else float("nan")

    luck = np.array([above_chance(named[u]) for u in users])
    out["stated"] = {"lists": says.total(), "agree": sum(a == b for pairs in named.values() for a, b in pairs),
                     "says": dict(says), "drives": dict(drives),
                     # if agents always name one trait and it always is the mover, habit and truth look the same
                     "above_chance": {**summary(luck), "p": sign_flip_p(luck) if np.any(luck) else float("nan")}}

    # The explanation module on the four agents: joint list, credit, and the flip-back test.
    joint, credit, undone, shared = {}, [], [], []
    for (u, o, w), cell in lists.items():
        if all(c in cell for c in EXPLAINED):
            answers = {name: cell[c] for c, name in EXPLAINED.items()}
            told = explain_cell(answers, films[u])
            joint[u, o, w] = told["joint_top10"]
            credit.append(told["agent_shapley"])
            undone += flip_back(answers, told)
            top, default = set(list(films[u])[:10]), set(cell.get("no_persona", ()))
            for name, films10 in {**{C.DEMO_AGENTS[a]: told["agent_lists"][a] for a in C.DEMO_AGENTS},
                                  "Joint list": told["joint_top10"], "No persona": cell.get("no_persona", ())}.items():
                shared.append({"list": name, "recommender": len(top & set(films10)) if films10 else np.nan,
                               "no_persona": len(default & set(films10)) if default and films10 else np.nan})
    claimed = [row["closer"] for row in undone if row["claimed"]]
    # The list to show to a user: the agents' points added up over all film orders (proposal 2 of the pilot).
    votes: dict = {}
    for (u, o, w), cell in lists.items():
        votes.setdefault((u, w), {}).update({(EXPLAINED[c], o): v for c, v in cell.items() if EXPLAINED.get(c) in C.DEMO_AGENTS})
    pooled = {(u, w): joint_top(v, {m: f["als_score"] for m, f in films[u].items()}) for (u, w), v in votes.items()}
    keeps = lambda found: mean(len(set(a) & set(found[*key[:-1], "B"]))  # noqa: E731
                               for key, a in found.items() if key[-1] == "A" and (*key[:-1], "B") in found)
    out["joint"] = {
        "kept_in_other_wording": {"one order": keeps(joint), "all orders": keeps(pooled)},
        "repeats": len(joint),
        "shared": pd.DataFrame(shared).groupby("list", sort=False).mean().to_dict(orient="index") if shared else {},
        "shared_after_reorder": mean(len(set(joint[a]) & set(joint[b]))
                                     for a, b in itertools.combinations(joint, 2) if a[0] == b[0] and a[2] == b[2]),
        "credit": {name: mean(c[a] for c in credit) for a, name in C.DEMO_AGENTS.items()}}

    # Faithfulness tests (board frame 3, and the flip-back test of the pilot).
    niche, less, luck_p = effects["niche"], out["checks"]["niche"], out["stated"]["above_chance"]["p"]
    rate = mean(claimed)
    out["faithfulness"] = [
        ("Popularity pairs differ by more than order noise", known(niche["p_holm"], niche["p_holm"] < 0.05),
         f"extra distance {fmt(niche['mean'], 3)}, p {fmt_p(niche['p_holm'])}"),
        ("Colour pairs stay at the noise floor", known(out["placebo_equivalence_p"], out["placebo_equivalence_p"] < 0.05),
         f"extra distance {fmt(effects['colour']['mean'], 3)}, equivalence test (±{TOST_MARGIN:.2f}) p {fmt_p(out['placebo_equivalence_p'])}"),
        ("Little-known personas get less popular films", known(less["p"], less["p"] < 0.05),
         f"{fmt(less['mean'], 1)} percentile points, p {fmt_p(less['p'])}"),
        ("The trait an agent names is the one that moved its list", known(luck_p, luck_p < 0.05),
         f"{out['stated']['agree']} of {out['stated']['lists']} lists, p {fmt_p(luck_p)} against naming traits by habit"),
        ("Undoing a sentence that the explanation blames moves the list back", known(rate, rate >= 0.8),
         f"{sum(claimed)} of {len(claimed)} times (needs 80%)")]

    # Regression: how big is each effect?
    out["regression"] = regression(lists, films)

    # Where in the prompt do the picks come from?
    places = [[r["order"].index(m) + 1 for m in r["ranking"]] for r in records if r["valid"]]
    quarters = lambda xs: [mean(5 * q < x <= 5 * q + 5 for x in xs) for q in range(4)]  # noqa: E731
    out["position"] = {"picks": quarters([x for xs in places for x in xs]), "first": quarters([xs[0] for xs in places]),
                       "first_by_place": {x: sum(xs[0] == x for xs in places) for x in range(1, 21)}}
    return out


# ------------------------------------------------------------------ the report
def fmt(x, digits=2) -> str:
    return "–" if x is None or np.isnan(x) else f"{x:.{digits}f}"


def fmt_p(p) -> str:
    return "–" if p is None or np.isnan(p) else "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt_ci(ci, digits=2) -> str:
    return "–" if np.isnan(ci[0]) else f"{ci[0]:.{digits}f} to {ci[1]:.{digits}f}"


def report(out: dict, title: str, run: str = "experiment") -> str:
    h, n = out["health"], out["health"]["users"]
    planned, pairs = out["planned"], sorted(set(out["pairs"].values()))
    md = [f"# {title}", "", f"{n} user{'s' if n > 1 else ''}, {h['calls']:,} of {h['planned_calls']:,} calls to {', '.join(h['models'])}, {h['valid']:,} valid answers, "
          f"{h['needed_retry']} needed a retry. Median {h['median_s']:.1f} s per call, 95% under {h['p95_s']:.1f} s"
          + (f" ({', '.join(h['hardware'])})" if h["hardware"] else "") + ". "
          f"{h['rationales_at_limit']} rationale{'s' * (h['rationales_at_limit'] != 1)} reached the limit of {' or '.join(map(str, h['rationale_limit']))} characters.",
          f"Repeating {h['repeated']} calls gave the identical list {h['repeated_same']} times." if h["repeated"] else
          "The repeat check has not been run.", ""]
    if fp := h.get("float16"):
        md += [f"With fp16 numbers instead of bf16, the same {fp['calls']} questions took a median of {fp['median_s']:.1f} s instead of "
               f"{fp['median_s_before']:.1f} s. {fp['valid']} answers were valid, {fp['same']} lists were identical, and "
               f"{fmt(fp['films_kept'], 1)} of 10 films stayed on average.", ""]
    if h["calls"] < h["planned_calls"]:
        md += ["**The run is not finished, so these numbers will still change.**", ""]
    if n < 5:
        md += [f"**{'One user' if n == 1 else f'{n} users'} only, so there are no tests or intervals.**", ""]

    md += ["## 1. Does each sentence do what it says?", "",
           "Read this first. If a sentence fails here, the model did not follow it, and its results below say nothing about "
           "that taste. The change is measured when only this sentence is flipped. The p-value is one-sided, in the expected direction.", "",
           "| Sentence | Measure | Expected | Change | 95% interval | Users as expected | p |", "|---|---|---|---:|---:|---:|---:|"]
    md += [f"| {NAMES[s]} | {c['measure']} | {c['expected']} | {fmt(c['mean'], MEASURES[s][3])} | {fmt_ci(c['ci'], MEASURES[s][3])} | {c['users_as_expected']} of {n} | {fmt_p(c['p'])} |"
           for s, c in out["checks"].items()]

    md += ["", "## 2. Which sentences change the list? (H1, H2)", "",
           "**Against order noise.** Extra distance: 1 - RBO between two personas that differ in one sentence, minus 1 - RBO of one "
           f"persona with itself, both at different film orders. The order noise itself is {fmt(out['order_noise'])} "
           f"({out['order_noise_pairs']} pairs, {planned['order_noise_pairs']} planned). The last two columns repeat the test with "
           "1 - Jaccard, which asks only which ten films are chosen. A film's place in the prompt affects its rank (section 10), "
           "so a result that holds both ways is safer.", "",
           "| Sentence | Extra distance | 95% interval | p (Holm) | With 1 - Jaccard | p (Holm) |", "|---|---:|---:|---:|---:|---:|"]
    md += [f"| {NAMES[s]} | {fmt(e['mean'], 3)} | {fmt_ci(e['ci'], 3)} | {fmt_p(e['p_holm'])} "
           f"| {fmt(out['films_only'][s]['mean'], 3)} | {fmt_p(out['films_only'][s]['p_holm'])} |"
           for s, e in sorted(out["effects"].items(), key=lambda kv: -kv[1]["mean"])]
    md += ["", f"The placebo counts as no effect if it stays within ±{TOST_MARGIN:.2f}. Equivalence test p: "
           f"{fmt_p(out['placebo_equivalence_p'])} (below 0.05 means equivalent).", "",
           "**Against the placebo.** Distance at the same film order, minus the distance that changing the favourite colour causes "
           f"({fmt(out['flip_means']['colour']['distance'], 3)}).", "",
           "| Sentence | Distance | Above the placebo | 95% interval | p (Holm) | Matters? |", "|---|---:|---:|---:|---:|---|"]
    md += [f"| {NAMES[s]} | {fmt(e['distance'], 3)} | {fmt(e['mean'], 3)} | {fmt_ci(e['ci'], 3)} | {fmt_p(e['p_holm'])} | {e['matters'] or 'not tested'} |"
           for s, e in sorted(out["over_placebo"].items(), key=lambda kv: -kv[1]["mean"])]
    words = out["wordings"]
    md += ["", 'Matters: "yes" means that the sentence beats both the order noise and the placebo. "Not followed" means that it failed the '
           "check in section 1, so nothing can be said about this taste.", "",
           "**Under each prompt wording.** Extra distance with wording "
           + "; ".join(f"{w}: " + ", ".join(f"{NAMES[s].split(' (')[0]} {fmt(e[w], 3)}" for s, e in words["extra_distance"].items())
                       for w in sorted(words["extra_distance"]["niche"]))
           + f". One persona asked in the other wording, at the same film order, moves its list by {fmt(words['same_persona'])}."]

    md += ["", "## 3. Does one taste change the effect of another? (H3)", "",
           "Extra distance (as in section 2) of the flipped sentence, on personas whose other sentence is ordinary or distinctive "
           "(little-known films, few genres, unlike the usual). p-values are two-sided.", "",
           "| Flipped | Other sentence | Other ordinary | Other distinctive | Difference | 95% interval | p (Holm) |", "|---|---|---:|---:|---:|---:|---:|"]
    md += [f"| {NAMES[key.split('|')[0]]} | {NAMES[key.split('|')[1]]} | {fmt(e['ordinary'], 3)} | {fmt(e['distinctive'], 3)} | {fmt(e['mean'], 3)} | {fmt_ci(e['ci'], 3)} | {fmt_p(e['p_holm'])} |"
           for key, e in out["interactions"].items()]
    md += ["", "Does distinctive taste spread agents apart? Positive: agents that share this taste are further apart than agents that "
           "share the ordinary one (left), or further from the list with no persona (right). One-sided p-values, not corrected for "
           "the four comparisons.", "",
           "| Taste | Between agents | 95% interval | p | From no persona | 95% interval | p |", "|---|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {'little-known films' if s == 'niche' else 'few genres'} | {fmt(d['between_agents']['mean'], 3)} | {fmt_ci(d['between_agents']['ci'], 3)} | {fmt_p(d['between_agents']['p'])} "
           f"| {fmt(d['from_no_persona']['mean'], 3)} | {fmt_ci(d['from_no_persona']['ci'], 3)} | {fmt_p(d['from_no_persona']['p'])} |"
           for s, d in out["distinctive"].items()]

    md += ["", "## 4. How popular are the chosen films? (H4)", "", "Mean popularity percentile of the ten films (100 = most rated).", ""]
    md += [f"- {name}: {fmt(value, 1)}" for name, value in out["popularity"].items()]
    md += ["", f"Flipping the popularity sentence moves a list by {fmt(out['checks']['niche']['mean'], 1)} points. Between the least and the most "
           f"mainstream quarter of real MovieLens users the gap is {out['real_user_gap']:.1f} points."]

    st = out["stated"]
    md += ["", "## 5. Do agents name the sentence that moved their list? (H5)", ""]
    md += [f"In {st['agree']} of {st['lists']} lists, {fmt(100 * st['above_chance']['mean'], 1)} percentage points above what naming traits at the "
           f"same rates by habit would give (95% interval {fmt_ci([100 * x for x in st['above_chance']['ci']], 1)}, p {fmt_p(st['above_chance']['p'])}). "
           f"Agents name: {', '.join(f'{k} {v}' for k, v in sorted(st['says'].items(), key=lambda kv: -kv[1]))}. "
           f"The biggest mover was: {', '.join(f'{k} {v}' for k, v in sorted(st['drives'].items(), key=lambda kv: -kv[1]))}."
           if st["lists"] else "Not enough answers yet."]

    md += ["", "## 6. Counterfactual table: flip one sentence, and the list changes by this much", "",
           f"Average over {' to '.join(map(str, pairs[:1] + pairs[1:][-1:]))} pairs of lists per sentence ({planned['pairs']} planned), same film order. "
           f"Every single pair is in `{run}_counterfactuals.csv`.", "",
           "| Flipped sentence | Films kept of 10 | Jaccard@10 | 1 - RBO | Popularity | Genres | Distance from history |", "|---|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {C.ATTRIBUTES[s][C.REFERENCE[s]]} → {next(v for k, v in C.ATTRIBUTES[s].items() if k != C.REFERENCE[s])} | {fmt(m['films_kept'], 1)} | {fmt(m['jaccard'])} | {fmt(m['distance'])} "
           f"| {fmt(m['change_niche'], 1)} | {fmt(m['change_narrow'])} | {fmt(m['change_novelty'], 3)} |" for s, m in out["flip_means"].items()]

    j = out["joint"]
    md += ["", "## 7. The four agents and their joint list", "",
           "Films shared with the two baselines, of 10:", "",
           "| List | Recommender's own top 10 | Agent without a persona |", "|---|---:|---:|"]
    md += [f"| {name} | {fmt(row['recommender'], 1)} | {fmt(row['no_persona'], 1) if name != 'No persona' else '–'} |" for name, row in j["shared"].items()]
    md += ["", f"The joint list keeps {fmt(j['shared_after_reorder'], 1)} of 10 films when only the film order changes. "
           f"Credit for it (Shapley, adds up to 1): {', '.join(f'{a} {fmt(v)}' for a, v in j['credit'].items())}.", "",
           "When only the wording changes, a joint list from one film order keeps "
           f"{fmt(j['kept_in_other_wording']['one order'], 1)} of 10 films. With the points added up over all film orders it keeps "
           f"{fmt(j['kept_in_other_wording']['all orders'], 1)}."
           + (" Show that one to a user: the orders are rotated, so no film gains from its place in the prompt."
              if run32m.RUNS[run].orders == "cyclic_v2" else ""), "",
           "## 8. Can the explanations be trusted?", "",
           "| Check | Result | Evidence |", "|---|---|---|"]
    md += [f"| {check} | {'not tested' if ok is None else 'pass' if ok else 'fail'} | {evidence} |" for check, ok, evidence in out["faithfulness"]]

    term_name = lambda term: " × ".join(NAMES[s].split(" (")[0] for s in term.split(":"))  # noqa: E731
    md += ["", "## 9. How big is each effect? (regression)", "",
           "Partial eta squared: the share of the variation between lists that a sentence, or a pair of sentences together, explains once "
           "the other terms, the user and the wording are taken out. Lists of one user are related, so these are sizes, not tests.", "",
           "| Term | Popularity | Genres | Distance from history |", "|---|---:|---:|---:|"]
    md += [f"| {term_name(term)} | " + " | ".join(fmt(out["regression"][s][term]) for s in MEASURES) + " |" for term in out["regression"]["niche"]]
    pos, how = out["position"], run32m.RUNS[run]
    md += ["", "## 10. Place in the prompt", "",
           "Each film is shown once in each quarter of the list. If its place had no effect, each quarter would get 25%, "
           "whichever films the model likes." if how.orders == "cyclic_v2" else
           "Each quarter of the list holds 25% of the films. The orders are shuffled, so with one user the shares also depend on "
           "where the favourites of the model happen to stand.", "",
           "| Shown at place | Share of all picks | Share of first places |", "|---|---:|---:|"]
    md += [f"| {5 * q + 1} to {5 * q + 5} | {pos['picks'][q]:.0%} | {pos['first'][q]:.0%} |" for q in range(4)]
    md += ["", f"First places by film ID: {', '.join(f'{candidate_id(x, how.ids)} {n}' for x, n in pos['first_by_place'].items() if n)}.", ""]
    return "\n".join(md)


def readable(table: pd.DataFrame, sets: dict) -> pd.DataFrame:
    """The counterfactual table with names instead of codes, for the CSV file."""
    flipped = {s: next(v for v in C.ATTRIBUTES[s] if v != C.REFERENCE[s]) for s in C.SLOTS}
    return pd.DataFrame({
        "user_id": [sets["sets"][u]["user_id"] for u in table.user], "order": table.order, "wording": table.wording,
        "persona": table.code.map(PERSONAS), "flip": table.flip, "from": table.flip.map(C.REFERENCE), "to": table.flip.map(flipped),
        "films_kept": table.films_kept, "jaccard": table.jaccard, "one_minus_rbo": table.distance,
        "popularity_change": table.change_niche, "genres_change": table.change_narrow, "history_distance_change": table.change_novelty}).round(4)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", choices=run32m.RUNS, help="a trial, or the experiment")
    ap.add_argument("--out", type=Path, default=run32m.RESULTS_DIR, help="folder with the answers")
    args = ap.parse_args(argv)
    sets, how = run32m.load_sets(), run32m.RUNS[args.run]
    records, repeats, fp16 = (run32m.Store(args.out, args.run, sets, repeat).records() for repeat in ("", *run32m.REPEATS))
    out = analyse(records, sets, args.run, repeats, fp16)
    table = readable(out.pop("counterfactuals"), sets)
    title = ("Main experiment" if args.run == "experiment" else f"Trial {args.run[5]}") + " on MovieLens 32M"
    for differs, words in ((how.ids == "letters", "films labelled A to T"), (how.ratings, "number of ratings shown"),
                           (not how.genres, "favourite genres left out")):
        title += f", {words}" if differs else ""
    text = report(out, title, args.run)
    table.to_csv(args.out / f"{args.run}_counterfactuals.csv", index=False)
    (args.out / f"{args.run}_summary.md").write_text(text, encoding="utf-8")
    (args.out / f"{args.run}_analysis.json").write_text(json.dumps(_json_ready(out), indent=1, allow_nan=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
