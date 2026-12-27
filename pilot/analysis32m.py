"""Analysis of the MovieLens 32M runs.

    python -m pilot.analysis32m              # ten users  -> results/main_ml32m/summary.md
    python -m pilot.analysis32m --dry-run    # trial user -> results/main_ml32m/dry_run_summary.md

This file was written before any 32M answer existed, so its tests were not chosen after
looking at results. It follows the approach report, with one rule added by PILOT_REVIEW.md:
the user is the unit. Each number is first averaged inside a user, over the eight backgrounds
(the other three sentences), the wordings and the candidate orders. Tests and intervals then
use one value per user:
  * p-values: exact sign-flip test over users, Holm-corrected over the four sentences;
  * intervals: 95% bootstrap, resampling users.
With only the trial user there is nothing to test, so the report gives descriptions only.

Main outcome, the same as in the pilot: how much further apart two lists are when one sentence
differs than when only the film order differs (1 - RBO, both sides at two different orders).
"""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pilot import config as C
from pilot import run32m
from pilot.analysis import TOST_MARGIN, _json_ready, holm, tost
from pilot.decision import agent_shapley, joint_top
from pilot.matched import pair_distances
from pilot.metrics import dist_from_history, genre_spread, mean_pop_pct, rbo

SEED = 2024
N_BOOT = 10_000
CODES = ["".join(bits) for bits in itertools.product("01", repeat=len(C.SLOTS))]  # '0000' = Reference
NAMES = {"niche": "Popularity", "narrow": "Genres", "novelty": "New things", "colour": "Favourite colour (placebo)"}
# Manipulation checks: the list measure each sentence should move, the direction, and decimals to print.
MOVES = {"niche": ("popularity percentile", mean_pop_pct, -1, 1),
         "narrow": ("distinct genres", genre_spread, -1, 2),
         "novelty": ("distance from history", dist_from_history, +1, 3)}


def code_of(record: dict) -> str:
    """'0000' to '1111' for personas (1 = flipped from the Reference), else the control's name."""
    if record["levels"] is None:
        return record["condition"]
    return "".join("0" if record["levels"][s] == C.REFERENCE[s] else "1" for s in C.SLOTS)


def pairs_for(slot: int) -> list[tuple[str, str]]:
    """The eight persona pairs that differ in this sentence only."""
    return [(c, c[:slot] + "1" + c[slot + 1:]) for c in CODES if c[slot] == "0"]


def distance(a: list, b: list) -> float:
    return 1 - rbo(a, b)


# ------------------------------------------------------------------ one value per user
def user_means(lists: dict, value) -> np.ndarray:
    """value(cells of one user) for every user, in user order. Users without data give nan."""
    users = sorted({s for s, _, _ in lists})
    return np.array([value({k[1:]: v for k, v in lists.items() if k[0] == u}, u) for u in users], dtype=float)


def mean(values) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def beyond_order(slot: int, backgrounds=None):
    """Between-personas distance minus same-persona distance, both across two film orders."""
    def value(cells, _):
        out = []
        for w in sorted({w for _, w in cells}):
            orders = sorted(o for o, w2 in cells if w2 == w)
            for a, b in backgrounds or pairs_for(slot):
                for i, j in itertools.combinations(orders, 2):
                    if all(c in cells[o, w] for c in (a, b) for o in (i, j)):
                        between, within = pair_distances(cells[i, w], cells[j, w], a, b)
                        out.append(between - within)
        return mean(out)
    return value


def same_order(pairs, measure):
    """Mean of measure(list a, list b) over persona pairs inside the same repeat."""
    return lambda cells, user: mean(measure(v[a], v[b], user) for v in cells.values() for a, b in pairs
                                    if a in v and b in v)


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


def summary(values: np.ndarray) -> dict:
    return {"mean": float(np.mean(values)), "ci": interval(values), "per_user": [float(v) for v in values]}


# ------------------------------------------------------------------ the analysis
def analyse(records: list[dict], sets: dict, repeats: list[dict] = ()) -> dict:
    films = [{f["movie_id"]: f for f in s["candidates"]} for s in sets["sets"]]
    lists: dict = {}
    for r in records:
        if r["valid"]:
            lists.setdefault((r["set_idx"], r["order_idx"], r["wording"]), {})[code_of(r)] = r["ranking"]
    if not lists:
        raise SystemExit("No valid answers yet. Run python -m pilot.run32m first.")
    users = sorted({s for s, _, _ in lists})
    seconds = [r["seconds_total"] for r in records]
    by_id = {r["run_id"]: r for r in records}
    out: dict = {"health": {
        "calls": len(records), "valid": sum(r["valid"] for r in records),
        "needed_retry": sum(r["n_attempts"] > 1 for r in records), "users": len(users),
        "median_s": float(np.median(seconds)), "p95_s": float(np.percentile(seconds, 95)),
        "hardware": sorted({r["hardware"] for r in records if r.get("hardware")}),
        "repeated": len(repeats), "repeated_same": sum(r["ranking"] == by_id[r["run_id"]]["ranking"] for r in repeats)}}

    # Does each sentence change the list more than reordering the films does?
    effects = {}
    for i, slot in enumerate(C.SLOTS):
        extra = user_means(lists, beyond_order(i))
        shared = user_means(lists, same_order(pairs_for(i), lambda a, b, u: len(set(a) & set(b))))
        effects[slot] = {**summary(extra), "p": sign_flip_p(extra), "shared_films": float(np.mean(shared)),
                         "same_order_distance": float(np.mean(user_means(lists, same_order(pairs_for(i), lambda a, b, u: distance(a, b)))))}
    adjusted = holm({s: e["p"] for s, e in effects.items()})
    for slot, effect in effects.items():
        effect["p_holm"] = adjusted[slot]
    out["effects"] = effects
    placebo = np.array(effects["colour"]["per_user"])
    out["placebo_equivalence_p"] = tost(placebo, TOST_MARGIN)
    out["order_noise"] = float(np.mean(user_means(lists, lambda cells, u: mean(
        distance(cells[i, w][c], cells[j, w][c]) for w in C.WORDINGS for i, j in itertools.combinations(range(run32m.N_ORDERS), 2)
        for c in CODES if c in cells.get((i, w), {}) and c in cells.get((j, w), {})))))

    # Does each sentence do what it says?
    out["checks"] = {}
    for slot, (label, measure, sign, _) in MOVES.items():
        change = user_means(lists, same_order(pairs_for(C.SLOTS.index(slot)),
                                              lambda a, b, u: measure(b, films[u]) - measure(a, films[u])))
        out["checks"][slot] = {"measure": label, "expected": "down" if sign < 0 else "up", **summary(change),
                               "users_as_expected": int(np.sum(sign * change > 0)), "p": sign_flip_p(sign * change)}

    # Do agents with distinctive taste disagree more with each other, and with no persona at all?
    out["distinctive"] = {}
    for slot in ("niche", "narrow"):
        i = C.SLOTS.index(slot)
        others = [(a, b) for j in range(len(C.SLOTS)) if j != i for a, b in pairs_for(j)]
        gap = lambda a, b, u: distance(a, b)  # noqa: E731
        spread = (user_means(lists, same_order([p for p in others if p[0][i] == "1"], gap))
                  - user_means(lists, same_order([p for p in others if p[0][i] == "0"], gap)))
        away = (user_means(lists, same_order([(c, "no_persona") for c in CODES if c[i] == "1"], gap))
                - user_means(lists, same_order([(c, "no_persona") for c in CODES if c[i] == "0"], gap)))
        out["distinctive"][slot] = {"between_agents": {**summary(spread), "p": sign_flip_p(spread)},
                                    "from_no_persona": {**summary(away), "p": sign_flip_p(away)}}

    # How popular are the lists by default?
    pop = {name: float(np.mean(user_means(lists, lambda cells, u, keep=keep: mean(
        mean_pop_pct(v[c], films[u]) for v in cells.values() for c in v if keep(c)))))
        for name, keep in {"well-known personas": lambda c: c in CODES and c[0] == "0",
                           "little-known personas": lambda c: c in CODES and c[0] == "1",
                           "no persona": lambda c: c == "no_persona",
                           "neutral persona": lambda c: c == "neutral"}.items()}
    pop["all 20 candidates"] = mean(mean_pop_pct(list(films[u]), films[u]) for u in users)
    pop["recommender's own top 10"] = mean(mean_pop_pct(list(films[u])[:10], films[u]) for u in users)
    out["popularity"] = pop

    # Is the trait an agent names the sentence that moves its list most?
    says, drives, agree, n = Counter(), Counter(), 0, 0
    for r in records:
        cell, code = lists.get((r["set_idx"], r["order_idx"], r["wording"]), {}), code_of(r)
        flips = {s: code[:i] + str(1 - int(code[i])) + code[i + 1:] for i, s in enumerate(C.SLOTS)} if code in CODES else {}
        if not r["valid"] or not flips or any(c not in cell for c in flips.values()):
            continue
        moved = {s: distance(r["ranking"], cell[c]) for s, c in flips.items()}
        driver = max(moved, key=moved.get) if any(moved.values()) else "none"
        n, agree = n + 1, agree + (r["key_trait"] == driver)
        says[r["key_trait"]] += 1
        drives[driver] += 1
    out["stated"] = {"lists": n, "agree": agree, "says": dict(says), "drives": dict(drives),
                     "agree_by_chance": sum(says[s] * drives[s] for s in C.KEY_TRAITS) / n if n else None}

    # The four demo agents and their joint list.
    demo = {a: "".join("0" if C.CONDITIONS[a][s] == C.REFERENCE[s] else "1" for s in C.SLOTS) for a in C.DEMO_AGENTS}
    joint, credit = {}, []
    for (u, o, w), cell in lists.items():
        if all(c in cell for c in demo.values()):
            votes, tie = {a: cell[c] for a, c in demo.items()}, {m: f["als_score"] for m, f in films[u].items()}
            joint[u, o, w] = {"joint": joint_top(votes, tie), "none": cell.get("no_persona")}
            credit.append(agent_shapley(votes, tie))
    out["joint"] = {
        "repeats": len(joint),
        "shared_with_recommender": mean(len(set(j["joint"]) & set(list(films[u])[:10])) for (u, _, _), j in joint.items()),
        "shared_with_no_persona": mean(len(set(j["joint"]) & set(j["none"])) for j in joint.values() if j["none"]),
        "shared_after_reorder": mean(len(set(joint[a]["joint"]) & set(joint[b]["joint"]))
                                     for a, b in itertools.combinations(joint, 2) if a[0] == b[0] and a[2] == b[2]),
        "credit": {C.DEMO_AGENTS[a]: mean(c[a] for c in credit) for a in demo}}

    # Where in the prompt do the picks come from?
    slots = [r["order"].index(m) for r in records if r["valid"] for m in r["ranking"]]
    firsts = [r["order"].index(r["ranking"][0]) for r in records if r["valid"]]
    out["position"] = {"picks_from_first_half": mean(s < 10 for s in slots), "first_from_first_half": mean(s < 10 for s in firsts)}
    return out


# ------------------------------------------------------------------ the report
def fmt(x, digits=2) -> str:
    return "–" if x is None or np.isnan(x) else f"{x:.{digits}f}"


def fmt_p(p) -> str:
    return "–" if p is None or np.isnan(p) else "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt_ci(ci, digits=2) -> str:
    return "–" if np.isnan(ci[0]) else f"{ci[0]:.{digits}f} to {ci[1]:.{digits}f}"


def report(out: dict, title: str) -> str:
    h, n = out["health"], out["health"]["users"]
    md = [f"# {title}", "", f"{n} user{'s' if n > 1 else ''}, {h['calls']} calls, {h['valid']} valid answers, {h['needed_retry']} needed a retry. "
          f"Median {h['median_s']:.1f} s per call, 95% under {h['p95_s']:.1f} s"
          + (f" ({', '.join(h['hardware'])})" if h["hardware"] else "") + ".",
          f"Repeating {h['repeated']} calls gave the identical list {h['repeated_same']} times." if h["repeated"] else
          "The repeat check has not been run.", ""]
    if n < 5:
        md += ["**This is the trial user. The numbers describe one person, so there are no tests or intervals.**", ""]
    md += ["## 1. Does each sentence change the list more than reordering the films?", "",
           "Extra distance: 1 - RBO between two personas that differ in one sentence, minus 1 - RBO of one persona "
           f"with itself, both at different film orders. The order noise itself is {out['order_noise']:.2f}. "
           "Films kept: how many of the ten stay when only this sentence changes and the order is the same.", "",
           "| Sentence | Extra distance | 95% interval | p (Holm) | Films kept of 10 |", "|---|---:|---:|---:|---:|"]
    md += [f"| {NAMES[s]} | {e['mean']:.3f} | {fmt_ci(e['ci'], 3)} | {fmt_p(e['p_holm'])} | {e['shared_films']:.1f} |"
           for s, e in sorted(out["effects"].items(), key=lambda kv: -kv[1]["mean"])]
    md += ["", f"The placebo counts as no effect if it stays within ±{TOST_MARGIN:.2f}: equivalence test p = "
           f"{fmt_p(out['placebo_equivalence_p'])} (below 0.05 means equivalent).", "",
           "## 2. Does each sentence do what it says?", "",
           "Change in the list when only this sentence is flipped. The p-value is one-sided, in the expected direction.", "",
           "| Sentence | Measure | Expected | Change | 95% interval | Users as expected | p |", "|---|---|---|---:|---:|---:|---:|"]
    md += [f"| {NAMES[s]} | {c['measure']} | {c['expected']} | {c['mean']:.{MOVES[s][3]}f} | {fmt_ci(c['ci'], MOVES[s][3])} | {c['users_as_expected']} of {n} | {fmt_p(c['p'])} |"
           for s, c in out["checks"].items()]
    md += ["", "## 3. Does distinctive taste cause more disagreement?", "",
           "Positive: agents that share this taste are further apart than agents that share the ordinary one "
           "(left), or further from the list with no persona (right). One-sided p-values, not corrected for "
           "the four comparisons.", "",
           "| Taste | Between agents | 95% interval | p | From no persona | 95% interval | p |", "|---|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {'little-known films' if s == 'niche' else 'few genres'} | {d['between_agents']['mean']:.3f} | {fmt_ci(d['between_agents']['ci'], 3)} | {fmt_p(d['between_agents']['p'])} "
           f"| {d['from_no_persona']['mean']:.3f} | {fmt_ci(d['from_no_persona']['ci'], 3)} | {fmt_p(d['from_no_persona']['p'])} |"
           for s, d in out["distinctive"].items()]
    md += ["", "## 4. How popular are the chosen films?", "", "Mean popularity percentile of the ten films (100 = most rated).", ""]
    md += [f"- {name}: {value:.1f}" for name, value in out["popularity"].items()]
    st = out["stated"]
    md += ["", "## 5. Is the trait an agent names the one that moves its list most?", ""]
    md += [f"In {st['agree']} of {st['lists']} lists. Naming traits at these rates by chance would give {st['agree_by_chance']:.0f}. "
           f"Agents name: {', '.join(f'{k} {v}' for k, v in sorted(st['says'].items(), key=lambda kv: -kv[1]))}. "
           f"The biggest mover was: {', '.join(f'{k} {v}' for k, v in sorted(st['drives'].items(), key=lambda kv: -kv[1]))}."
           if st["lists"] else "Not enough answers yet."]
    j = out["joint"]
    md += ["", "## 6. The four agents' joint list", "",
           f"- Films shared with the recommender's own top 10: {fmt(j['shared_with_recommender'], 1)} of 10",
           f"- Films shared with one agent without a persona: {fmt(j['shared_with_no_persona'], 1)} of 10",
           f"- Films that stay when only the film order changes: {fmt(j['shared_after_reorder'], 1)} of 10",
           f"- Credit (Shapley, adds up to 1): {', '.join(f'{a} {fmt(v)}' for a, v in j['credit'].items())}", "",
           "## 7. Position in the prompt", "",
           f"The first ten films shown supplied {out['position']['picks_from_first_half']:.0%} of all picks and "
           f"{out['position']['first_from_first_half']:.0%} of first places. Without position bias both would be 50%.", ""]
    return "\n".join(md)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="the trial user instead of the ten users")
    ap.add_argument("--out", type=Path, default=run32m.RESULTS_DIR, help="folder with the answers")
    args = ap.parse_args(argv)
    sets = run32m.load_sets()
    name = "dry_run" if args.dry_run else "runs"
    records = run32m.Store(args.out / f"{name}.jsonl", sets).records()
    repeats = run32m.Store(args.out / f"{name}_determinism.jsonl", sets).records()
    out = analyse(records, sets, repeats)
    text = report(out, "Trial run on MovieLens 32M" if args.dry_run else "Main experiment on MovieLens 32M")
    prefix = "dry_run_" if args.dry_run else ""
    (args.out / f"{prefix}summary.md").write_text(text, encoding="utf-8")
    (args.out / f"{prefix}analysis.json").write_text(json.dumps(_json_ready(out), indent=1, allow_nan=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
