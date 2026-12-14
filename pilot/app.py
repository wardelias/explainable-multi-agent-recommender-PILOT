"""Gradio UI (board frame 1, "Gradio UI"; frame 3, "what the user sees").

Usage:  python -m pilot.app        then open http://127.0.0.1:7860

Pick a run cell (candidate set, order, wording). The app shows the four demo
agents' independent top-10 lists, the Borda joint top-10 with 3 alternatives,
the Shapley value of each agent, the template explanation and the
faithfulness checks. It reads the results store (runs.jsonl), so it needs no
model; `python -m pilot.demo_graph` makes the same decision with live calls.
"""

import json

import gradio as gr
import pandas as pd

from pilot import config as C
from pilot.explain import explain_cell, render_text
from pilot.personas import taste_sentences
from pilot.run import load_sets
from pilot.tracking import RunStore

NAMES = C.DEMO_AGENTS


def load_store():
    lists = {}
    for r in RunStore(C.OUT_DIR / "runs.jsonl").records():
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
    header = (f"**User {sets['sets'][key[0]]['user_id']}**, recent movies: "
              + "; ".join(h["title"] for h in hist)
              + f"  \nWording {w} (board {'Prompt 2' if w == 'A' else 'Prompt 1'}), candidate order {key[1]}. "
              "`*` = popular film (top 10% by number of ratings); the agents never see this.")
    personas = "\n".join(f"* **{NAMES[a]}**: " + " ".join(taste_sentences(a)) for a in NAMES)

    agent_table = pd.DataFrame({NAMES[a]: [title(m) for m in e["agent_lists"][a]] for a in NAMES},
                               index=range(1, 11)).reset_index(names="rank")
    joint = pd.DataFrame([
        {"#": str(i) if i <= 10 else "alt", "film": title(r["movie_id"]), "Borda points": r["points"],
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


def faithfulness_md() -> str:
    path = C.OUT_DIR / "analysis.json"
    if not path.exists():
        return "_Run `python -m pilot.analysis` to fill in the faithfulness checks._"
    checks = json.loads(path.read_text()).get("faithfulness", [])
    rows = ["| check (over all runs) | result | evidence |", "|---|---|---|"]
    rows += [f"| {c['check']} | {c['result']} | {c['evidence']} |" for c in checks]
    return "\n".join(rows)


def build():
    sets, store = load_sets(), load_store()
    cells = [f"{w}-s{s}-o{o}" for (s, o, w) in sorted(store, key=lambda k: (k[2], k[0], k[1]))]
    if not cells:
        raise SystemExit("no complete run cells yet: run `python -m pilot.run` first")
    with gr.Blocks(title="Explainable multi-agent recommender - pilot") as demo:
        gr.Markdown("# Explainable multi-agent recommender (pilot)\n"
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
        gr.Markdown("### Faithfulness checks\n" + faithfulness_md())
        outputs = [header, personas, agents, joint, shap, attr, text]
        cell.change(lambda c: show(c, sets, store), cell, outputs)
        demo.load(lambda c: show(c, sets, store), cell, outputs)
    return demo


if __name__ == "__main__":
    build().launch()
