"""Build the pilot's web page from the saved answers.

    python -m pilot.frontend        # writes docs/index.html

The page is one file and needs no server and no model. Every list on it is an answer the
model really gave. When someone switches an agent off or changes one of its sentences, the
page looks up the saved answer for that persona and counts the votes again, with the same
rule as pilot.decision. tests/test_frontend.py checks the page's results against that module.

The page is pilot/frontend.html with the data below in place of its /*DATA*/ marker and the
fonts in place of /*FONTS*/, so it also works offline.
"""

import argparse
import base64
import json
from pathlib import Path

from pilot import config as C
from pilot import run32m
from pilot.experiment import load_sets
from pilot.prompts import SYSTEM_PROMPT, user_prompt
from pilot.tracking import RunStore

TEMPLATE = Path(__file__).with_name("frontend.html")
OUT_PATH = C.ROOT / "docs" / "index.html"
FONTS = {"Sofia Sans": "sofia-sans", "Sofia Sans Extra Condensed": "sofia-sans-extra-condensed"}  # OFL licence

# Display order: the two agents that like well-known films, then the two that like little-known ones.
AGENTS = ("reference", "genre_loyalist", "hidden_gem", "deep_cut")

# How each persona sentence is named on the page: row label, then the two levels.
LABELS = {
    "niche": ("Popularity", "well-known", "little-known"),
    "narrow": ("Genres", "many", "few"),
    "novelty": ("New things", "familiar", "different"),
    "colour": ("Favourite colour", "blue", "green"),
}


def persona_code(spec) -> str:
    """'0000' is the Reference; a 1 marks a flipped sentence, in the order of C.SLOTS."""
    if spec is None:
        return "none"
    if spec == "neutral":
        return "neutral"
    return "".join("0" if spec[slot] == C.REFERENCE[slot] else "1" for slot in C.SLOTS)


class _Hole(str):
    """A placeholder that stays as it is where the prompt formats a number."""

    def __format__(self, spec: str) -> str:
        return str(self)


def prompt_template(wording: str, version: str, with_genres: bool = False, ratings: bool = False) -> str:
    """The prompt with {h0}.. for history, {t0}.. for taste, {c0}/{g0}/{n0}.. for the candidates."""
    return user_prompt([{"title": f"{{h{i}}}"} for i in range(C.HISTORY_LEN)],
                       [f"{{t{i}}}" for i in range(len(C.SLOTS))],
                       [{"title": f"{{c{i}}}", "genres": [f"{{g{i}}}"], "n_ratings": _Hole(f"{{n{i}}}")}
                        for i in range(C.N_POPULAR + C.N_LONG_TAIL)],
                       wording, version, ["{genres}"] if with_genres else None, ratings=ratings)


def user_case(cset: dict, runs: list[dict], score: str, title=lambda t: t, genres: str = "") -> dict:
    """One user: history, the 20 films (best recommender score first) and every saved answer."""
    films = sorted(cset["candidates"], key=lambda f: (-f[score], f["movie_id"]))  # = Borda tie-break order
    index = {f["movie_id"]: i for i, f in enumerate(films)}
    answers: dict = {}
    for r in runs:
        if not r["valid"]:
            continue
        cell = answers.setdefault(f"{r['wording']}{r['order_idx']}", {"order": [index[m] for m in r["order"]]})
        spec = r["levels"] or ("neutral" if r["condition"] == "neutral" else None)
        cell[persona_code(spec)] = {"list": [index[m] for m in r["ranking"]],
                                    "says": r["key_trait"], "why": r["rationale"]}
    return {
        "id": int(cset["user_id"]), "genres": genres,
        "history": [title(h["title"]) for h in cset["history"]],
        "films": [{"id": int(f["movie_id"]), "title": title(f["title"]), "genres": f["genres"],
                   "ratings": int(f["n_ratings"]), "pct": round(f["pop_pct"], 1),
                   "popular": f["group"] == "popular"} for f in films],
        "answers": dict(sorted(answers.items())),
    }


def evidence(recommender: str) -> dict:
    """The pilot-wide results the page quotes, from the same analysis as summary.md."""
    from pilot.analysis import analyse

    _, out = analyse(recommender)
    tests, h4, h5 = out["h1"]["matched_tests"], out["h4"], out["h5"]["paired"]
    back, placebo = out["flip_back"], out["h1"]["placebo_contrast"]["mean"]
    popularity = next(r for r in out["manipulation_checks"]
                      if r["attribute"] == "niche" and r["metric"] == "mean_pop_pct")
    moved, cells = popularity["cells moved as expected"].split("/")
    results = [c["result"] for c in out["faithfulness"]]
    checks = [
        ("Changing the popularity sentence changes the list more than reshuffling the films does.",
         f"{tests['niche']['separate']['effect']:.2f} more distance than a reshuffle gives."),
        ("Changing the favourite colour does no more than reshuffling the films.",
         f"{placebo:.3f} more distance, inside the ±{out['h1']['tost_margin']:.1f} allowed."),
        ("Agents told to like little-known films do pick less popular films.",
         f"{-h4['mean_shift']:.1f} percentile points less popular on average, and lower in {moved} of {cells} repeats."),
        ("The reason an agent names is the sentence we changed.",
         f"It names it in {h5['flip_hits']} of {h5['pairs']} lists, but the unchanged Reference names the same "
         f"one in {h5['reference_hits']} of {h5['pairs']}."),
        ("Undoing a sentence we said mattered brings the list back towards the Reference.",
         f"It did in {back['claimed_and_closer']} of {back['claimed']} cases, "
         f"{back['claimed_and_closer'] / back['claimed']:.1%}. The bar was 80%."),
    ]
    assert len(checks) == len(results), "pilot.analysis changed its faithfulness checks"
    return {
        "calls": out["health"]["calls"], "valid": out["health"]["valid"],
        "effects": [{"slot": s, "effect": round(tests[s]["separate"]["effect"], 4),
                     "p": tests[s]["separate"]["holm"], "p_joint": tests[s]["joint"]["holm"]} for s in C.SLOTS],
        "popularity": {"mainstream": round(h4["default_lean"]["reference"], 1),
                       "niche": round(h4["default_lean"]["flip_niche"], 1),
                       "candidates": round(h4["default_lean"]["all 20 candidates (random-pick expectation)"], 1)},
        "checks": [{"text": t, "result": r, "evidence": e} for (t, e), r in zip(checks, results)],
    }


def pilot_source(recommender: str, short: str, name: str, about: str) -> dict:
    """One of the two finished 1M pilots."""
    sets = load_sets(recommender)["sets"]
    runs = RunStore(C.results_dir(recommender) / "runs.jsonl", load_sets(recommender)).records()
    version = C.protocol_tags("original")["prompt_version"]
    return {
        "id": recommender, "short": short, "name": name, "about": about, "dataset": "MovieLens 1M",
        "model": C.MODEL_ID, "of": None,
        "prompts": {w: prompt_template(w, version) for w in C.WORDINGS},
        "users": [user_case(s, [r for r in runs if r["set_idx"] == i],
                            "als_score" if recommender == "als" else "content_score")
                  for i, s in enumerate(sets)],
        "evidence": evidence(recommender),
    }


def sources_32m(folder: Path = run32m.RESULTS_DIR) -> list[dict]:
    """The newest 32M run of each model, small model first: of trial 4, only the question it chose.

    "of" ties the bigger model to the same users and films, so the page offers it as a second model.
    Users without any answer are left out.
    """
    sets, newest = run32m.load_sets(), {}
    for run in ("experiment", "trial4_ratings", "trial1"):
        how = run32m.RUNS[run]
        if how.model not in newest and (records := run32m.Store(folder, run, sets).records()):
            newest[how.model] = how, records
    out: list[dict] = []
    for model in sorted(newest):
        how, records = newest[model]
        users = [user_case(s, mine, "als_score", run32m.tidy_title, ", ".join(run32m.favourite_genres(s)))
                 for i, s in enumerate(sets["sets"]) if (mine := [r for r in records if r["set_idx"] == i])]
        # the page offers a second model only for the same users: the experiment has other users than the trial
        same = bool(out) and [u["id"] for u in users] == [u["id"] for u in out[0]["users"]]
        out.append({
            "id": f"ml32m-{model.split('-')[-1].lower()}", "short": "32M experiment" if out and not same else "32M viewers",
            "name": "Similar viewers, 32M (ALS)",
            "about": "the same method (ALS), learned from 32 million ratings.", "dataset": "MovieLens 32M",
            "model": model, "of": out[0]["id"] if same else None,
            "prompts": {w: prompt_template(w, "v2_no_example", how.genres, how.ratings) for w in C.WORDINGS},
            "ratings": how.ratings,
            "users": users, "evidence": None,
        })
    return out


def page_data(folder_32m: Path = run32m.RESULTS_DIR) -> dict:
    sources = [
        pilot_source("als", "Similar viewers", "Similar viewers (ALS)",
                     "films liked by people with similar ratings, learned from 1 million ratings (ALS)."),
        pilot_source("content", "Similar films", "Similar films (content)",
                     "films whose title and genres are closest to the five films this user liked."),
        *sources_32m(folder_32m),
    ]
    return {
        "system": SYSTEM_PROMPT,
        "slots": [{"id": s, "label": LABELS[s][0], "levels": LABELS[s][1:],
                   "sentences": [C.ATTRIBUTES[s][C.REFERENCE[s]],
                                 next(v for k, v in C.ATTRIBUTES[s].items() if k != C.REFERENCE[s])]}
                  for s in C.SLOTS],
        "agents": [{"id": a, "name": C.DEMO_AGENTS[a], "code": persona_code(C.CONDITIONS[a])} for a in AGENTS],
        "sources": sources,
    }


def font_css() -> str:
    faces = []
    for family, name in FONTS.items():
        font = base64.b64encode((TEMPLATE.parent / "fonts" / f"{name}.woff2").read_bytes()).decode()
        faces.append(f"@font-face {{ font-family: '{family}'; font-weight: 1 1000; font-display: swap; "
                     f"src: url(data:font/woff2;base64,{font}) format('woff2'); }}")
    return "\n".join(faces)


def render(data: dict) -> str:
    template = TEMPLATE.read_text(encoding="utf-8")
    assert template.count("/*DATA*/") == template.count("/*FONTS*/") == 1
    # "<" is escaped so that no title or rationale can close the script tag
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*FONTS*/", font_css()).replace("/*DATA*/", payload)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = page_data()
    args.out.write_text(render(data), encoding="utf-8", newline="\n")
    print(f"Saved {args.out} ({args.out.stat().st_size / 1024:.0f} KB): "
          + ", ".join(f"{s['name']} with {len(s['users'])} users and {s['model'].split('/')[-1]}" for s in data["sources"]))


if __name__ == "__main__":
    main()
