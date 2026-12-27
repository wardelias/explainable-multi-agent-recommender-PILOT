"""Gradio UI (board frame 1, "Gradio UI"; frame 3, "what the user sees").

Usage:  python -m pilot.app        then open http://127.0.0.1:7860

The first tab is the web page for users (docs/index.html, built by
`python -m pilot.frontend`): choose a user, switch agents off, change a taste, and see
which films move and why. The second tab holds the tables behind one run cell (candidate
set, order, wording): the four demo agents' top-10 lists, the Borda joint top-10 with 3
alternatives, the Shapley values, the template explanation and the faithfulness checks.
Both read saved answers, so no model is needed; `python -m pilot.demo_graph` makes the
same decision with live calls.
"""

import argparse
import html
import json

import gradio as gr
import pandas as pd

from pilot import config as C
from pilot.experiment import fingerprint, load_sets
from pilot.explain import explain_cell, render_text
from pilot.frontend import OUT_PATH as PAGE
from pilot.personas import taste_sentences
from pilot.tracking import RunStore

NAMES = C.DEMO_AGENTS


def load_store(recommender="content", sets=None, protocol="original"):
    lists = {}
    sets = sets or load_sets(recommender)
    for r in RunStore(C.results_dir(recommender, protocol) / "runs.jsonl", sets, protocol).records():
        if r["valid"]:
            lists.setdefault((r["set_idx"], r["order_idx"], r["wording"]), {})[r["condition"]] = r["ranking"]
    needed = (*C.DEMO_AGENTS, "flip_niche", "flip_narrow", "flip_different")
    return {k: v for k, v in lists.items() if all(c in v for c in needed)}


def show(cell_label: str, sets: dict, store: dict):
    w, s, o = cell_label.split("-")
    key = (int(s[1:]), int(o[1:]), w)
    films = {c["movie_id"]: c for c in sets["sets"][key[0]]["candidates"]}
    title = lambda m: f"{films[m]['title']}{' *' if films[m]['group'] == 'popular' else ''}"  # noqa: E731
    e = explain_cell(store[key], films)

    hist = sets["sets"][key[0]]["history"]
    method = "ALS" if e["tie_break"] == "als_score" else "history cosine"
    header = (f"**Candidate selection and tie-breaking** · {method}  \n"
              f"**User {sets['sets'][key[0]]['user_id']}**, recent movies: "
              + "; ".join(h["title"] for h in hist)
              + f"  \nWording {w} (board {'Prompt 2' if w == 'A' else 'Prompt 1'}), candidate order {key[1]}. "
              "`*` = popular film (top 10% by number of ratings); the agents never see this.")
    personas = "\n".join(f"* **{NAMES[a]}**: " + " ".join(taste_sentences(a)) for a in NAMES)

    agent_table = pd.DataFrame({NAMES[a]: [title(m) for m in e["agent_lists"][a]] for a in NAMES},
                               index=range(1, 11)).reset_index(names="rank")
    joint = pd.DataFrame([
        {"#": str(i) if i <= 10 else "alt", "film": title(r["movie_id"]), "Borda points": r["points"],
         method: round(films[r["movie_id"]][e["tie_break"]], 5),
         "ranked by": ", ".join(f"{NAMES[a]} #{k}" for a, k in r["ranks"].items())}
        for i, r in enumerate(e["borda"][:13], start=1)
    ])
    shap = pd.DataFrame([{"agent": NAMES[a], "Shapley value": round(v, 3)} for a, v in e["agent_shapley"].items()])
    attr = pd.DataFrame([
        {"agent": NAMES[a], "sentence": s, "part of 1-RBO": round(v, 3),
         "pop. shift (pct pts)": round(d["pop_shift_shapley"][s], 1)}
        for a, d in e["attribute_shapley"].items() for s, v in d["disagreement_shapley"].items()
    ])
    return header, personas, agent_table, joint, shap, attr, render_text(e, films)


def faithfulness_md(recommender="content", protocol="original") -> str:
    path = C.results_dir(recommender, protocol) / "analysis.json"
    if not path.exists():
        return f"_Run python -m pilot.analysis --recommender {recommender} --protocol {protocol} to fill in the checks._"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("protocol", "original") != protocol:
        return "_Protocol mismatch. Re-run the analysis for this grid._"
    if "matched_tests" not in report.get("h1", {}):
        return (f"_Historical analysis. Run python -m pilot.analysis --recommender {recommender} "
                f"--protocol {protocol} to compute matched tests._")
    if report.get("candidate_sha256") != fingerprint(load_sets(recommender)):
        return "_The candidates changed. Run the analysis again._"
    checks = report.get("faithfulness", [])
    rows = ["| check (over all runs) | result | evidence |", "|---|---|---|"]
    rows += [f"| {c['check']} | {c['result']} | {c['evidence']} |" for c in checks]
    return "\n".join(rows)


def page_frame() -> str:
    """The web page in a frame of its own, so that its styles and Gradio's stay apart."""
    if not PAGE.exists():
        return "<p>Run python -m pilot.frontend first.</p>"
    return (f'<iframe title="Film agents pilot" srcdoc="{html.escape(PAGE.read_text(encoding="utf-8"))}" '
            'style="width: 100%; height: calc(100vh - 110px); min-height: 640px; border: 0"></iframe>')


def build(recommender="content", protocol="original"):
    sets = load_sets(recommender)
    store = load_store(recommender, sets, protocol)
    cells = [f"{w}-s{s}-o{o}" for (s, o, w) in sorted(store, key=lambda k: (k[2], k[0], k[1]))]
    if not cells:
        raise SystemExit(f"No complete cells yet. Run python -m pilot.run --recommender {recommender} --protocol {protocol} first.")
    with gr.Blocks(title="Explainable multi-agent recommender - pilot", fill_width=True) as demo:
        with gr.Tab("Interface"):
            gr.HTML(page_frame())
        with gr.Tab("Tables"):
            gr.Markdown(f"# Explainable multi-agent recommender ({recommender}, {protocol})\n"
                        "Four persona agents re-rank the same 20 candidates **independently**; a Borda count "
                        "in code combines their lists; the explanation is a template filled with numbers "
                        "from counterfactual runs (no LLM).")
            cell = gr.Dropdown(cells, value=cells[0], label="Run cell (wording-set-order)")
            header = gr.Markdown()
            with gr.Accordion("Personas (the only part of the prompt that differs)", open=False):
                personas = gr.Markdown()
            gr.Markdown("### Each agent's top-10")
            agents = gr.Dataframe(interactive=False, wrap=True,
                                  column_widths=["7%", "23.25%", "23.25%", "23.25%", "23.25%"])
            gr.Markdown("### Joint top-10 (Borda) and 3 alternatives")
            joint = gr.Dataframe(interactive=False, wrap=True)
            with gr.Row():
                shap = gr.Dataframe(label="Shapley value per agent (adds up to 1)", interactive=False, scale=1)
                attr = gr.Dataframe(label="Shapley over persona sentences: how the agent's 1-RBO from the "
                                          "Reference, and its popularity shift, split over its flipped sentences",
                                    interactive=False, scale=2)
            text = gr.Textbox(label="What the user sees (template explanation)", lines=26, max_lines=60)
            gr.Markdown("### Faithfulness checks\n" + faithfulness_md(recommender, protocol))
            outputs = [header, personas, agents, joint, shap, attr, text]
            cell.change(lambda c: show(c, sets, store), cell, outputs)
        demo.load(lambda c: show(c, sets, store), cell, outputs)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    C.add_grid_args(parser)
    build(**vars(parser.parse_args())).launch()
