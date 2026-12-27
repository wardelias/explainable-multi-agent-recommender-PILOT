"""Demo pipeline as a LangGraph graph (board: "LangGraph for the demo").

    START ─┬─> Reference ───────────┐
           ├─> Hidden-Gem Explorer ─┤
           ├─> Genre Loyalist ──────┼─> Borda decision ─> explanation ─> END
           └─> Deep-Cut Fan ────────┘

The four agent nodes run in parallel and only write their own output into the
shared state. No agent reads another agent's answer: there is no discussion
step. The decision node is plain code (Borda). The explanation node looks up
the stored single-flip counterfactual runs for the same cell (the "results
store") and fills a text template; it makes no LLM call.

Usage:
    python -m pilot.demo_graph                 # live: 4 model calls for cell A-s0-o0
    python -m pilot.demo_graph --replay        # no model: reuse the grid's stored answers
    python -m pilot.demo_graph --set 1 --order 2 --wording B
Append --recommender als to use the ALS grid in results/pilot_als.
"""

import argparse
import json
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from pilot import config as C
from pilot.agent import make_request, rank
from pilot.experiment import fingerprint, load_sets
from pilot.explain import explain_cell, render_text
from pilot.personas import taste_sentences
from pilot.run import run_id
from pilot.tracking import RunStore, trace_graph


class DemoState(TypedDict):
    set_idx: int
    order_idx: int
    wording: str
    # each agent node returns {"agent_outputs": {name: output}}; the reducer merges them
    agent_outputs: Annotated[dict, operator.or_]
    decision: dict
    explanation: str


def build_graph(llm, sets: dict, stored: dict | None, protocol="original"):
    directory = C.results_dir(sets.get("recommender", "content"), protocol)

    def agent_node(condition: str):
        def node(state: DemoState) -> dict:
            s, o, w = state["set_idx"], state["order_idx"], state["wording"]
            cset = sets["sets"][s]
            if stored is not None:  # replay from the results store
                rec = stored[run_id(condition, s, o, w)]
                ranking, ids, out, live = rec["ranking"], rec["ranking_ids"], rec, False
            else:
                req = make_request(condition, cset, s, o, w, protocol)
                res = rank(llm, req["messages"], req["ids"])
                out = res["output"]
                ids = out["ranking"]
                ranking = [req["id_to_movie"][x] for x in ids]
                live = True
            return {"agent_outputs": {condition: {
                "name": C.DEMO_AGENTS[condition], "taste": taste_sentences(condition),
                "ranking": ranking, "ranking_ids": ids, "rationale": out["rationale"],
                "key_trait": out["key_trait"], "live_call": live,
            }}}
        return node

    def decide(state: DemoState) -> dict:
        s, o, w = state["set_idx"], state["order_idx"], state["wording"]
        films = {c["movie_id"]: c for c in sets["sets"][s]["candidates"]}
        lists = {a: v["ranking"] for a, v in state["agent_outputs"].items()}
        # counterfactual lookup: the single-flip runs of the same cell
        grid = {r["run_id"]: r for r in RunStore(directory / "runs.jsonl", sets, protocol).records() if r["valid"]}
        for cond in ("flip_niche", "flip_narrow", "flip_different"):
            rec = grid.get(run_id(cond, s, o, w))
            if rec is None:
                raise RuntimeError(f"counterfactual run {run_id(cond, s, o, w)} missing: run the grid first")
            lists[cond] = rec["ranking"]
        return {"decision": explain_cell(lists, films)}

    def explain(state: DemoState) -> dict:
        films = {c["movie_id"]: c for c in sets["sets"][state["set_idx"]]["candidates"]}
        return {"explanation": render_text(state["decision"], films)}

    g = StateGraph(DemoState)
    for cond in C.DEMO_AGENTS:
        g.add_node(cond, agent_node(cond))
        g.add_edge(START, cond)
        g.add_edge(cond, "decide")
    g.add_node("decide", decide)
    g.add_node("explain", explain)
    g.add_edge("decide", "explain")
    g.add_edge("explain", END)
    return g.compile()


def main():
    ap = argparse.ArgumentParser()
    C.add_grid_args(ap)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--set", type=int, default=0)
    ap.add_argument("--order", type=int, default=0)
    ap.add_argument("--wording", default="A")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    directory = C.results_dir(args.recommender, args.protocol)
    sets = load_sets(args.recommender)
    grid = {r["run_id"]: r for r in RunStore(directory / "runs.jsonl", sets, args.protocol).records()}
    required = ["flip_niche", "flip_narrow", "flip_different"]
    if args.replay:
        required.extend(C.DEMO_AGENTS)
    for condition in required:
        name = run_id(condition, args.set, args.order, args.wording)
        if not grid.get(name, {}).get("valid"):
            raise SystemExit(f"Missing valid {name}. Run python -m pilot.run --recommender {args.recommender} --protocol {args.protocol} first.")
    stored, llm = None, None
    if args.replay:
        stored = grid
    else:
        from pilot.llm import LocalLLM

        sample = grid[run_id("flip_niche", args.set, args.order, args.wording)]
        llm = LocalLLM(sample["model_id"], constrained=sample["constrained"])
    if not args.no_mlflow:
        trace_graph(llm, directory / "mlflow")
    graph = build_graph(llm, sets, stored, args.protocol)
    state = graph.invoke({"set_idx": args.set, "order_idx": args.order, "wording": args.wording,
                          "agent_outputs": {}})

    # same answers as in the grid? (greedy decoding -> they should be)
    for cond, out in state["agent_outputs"].items():
        rec = grid.get(run_id(cond, args.set, args.order, args.wording))
        out["same_as_grid"] = bool(rec and rec["ranking"] == out["ranking"])

    cset = sets["sets"][args.set]
    result = {
        **C.protocol_tags(args.protocol),
        "recommender": args.recommender, "candidate_sha256": fingerprint(sets),
        "cell": {"set_idx": args.set, "order_idx": args.order, "wording": args.wording,
                 "user_id": cset["user_id"]},
        "history": cset["history"], "candidates": cset["candidates"],
        "agents": state["agent_outputs"], "decision": state["decision"],
        "explanation": state["explanation"],
        "graph_mermaid": graph.get_graph().draw_mermaid(),
    }
    path = directory / "demo_run.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=list), encoding="utf-8")
    print(state["explanation"])
    print("\nsame top-10 as in the grid:", {c: o["same_as_grid"] for c, o in state["agent_outputs"].items()})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
