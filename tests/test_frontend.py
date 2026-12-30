"""The web page counts votes in JavaScript. These tests run that code in Node and compare
every repeat, every subset of agents and every changed sentence with the Python modules."""

import itertools
import json
import re
import shutil
import subprocess

import pytest

from pilot import config as C
from pilot import run32m
from pilot.decision import borda, joint_top
from pilot.experiment import load_sets
from pilot.explain import attribute_shapley, disagreement, explain_cell
from pilot.metrics import rbo
from pilot.tracking import RunStore

pytest.importorskip("tabulate", reason="the page quotes pilot.analysis, which needs tabulate")
from pilot import frontend as F  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


@pytest.fixture(scope="module")
def data():
    return F.page_data(C.ROOT / "no-32m-answers-here")


def run_js(code: str, data: dict, tmp_path):
    engine = re.search(r'<script id="engine">(.*?)</script>', F.TEMPLATE.read_text(encoding="utf-8"), re.S)[1]
    script = tmp_path / "check.js"
    script.write_text(f"{engine}\nconst DATA = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n{code}", encoding="utf-8")
    done = subprocess.run(["node", str(script)], input=json.dumps(data), capture_output=True, text=True,
                          encoding="utf-8", check=True)
    return json.loads(done.stdout)


def saved(recommender):
    """(set, order, wording) -> condition -> record, and the films of each set."""
    sets = load_sets(recommender)
    cells: dict = {}
    for r in RunStore(C.results_dir(recommender) / "runs.jsonl", sets).records():
        cells.setdefault((r["set_idx"], r["order_idx"], r["wording"]), {})[r["condition"]] = r
    return cells, [{f["movie_id"]: f for f in s["candidates"]} for s in sets["sets"]]


def test_the_committed_page_is_current(data):
    data = F.page_data()  # with the newest 32M run
    assert F.OUT_PATH.read_text(encoding="utf-8") == F.render(data), "run python -m pilot.frontend"


@pytest.mark.parametrize("position, recommender", [(0, "als"), (1, "content")])
def test_every_saved_answer_is_on_the_page(data, position, recommender):
    cells, _ = saved(recommender)
    assert len(cells) == 16
    for (s, o, w), by_condition in cells.items():
        user = data["sources"][position]["users"][s]
        ids = [f["id"] for f in user["films"]]
        cell = user["answers"][f"{w}{o}"]
        assert len(cell) == 11  # the order and ten conditions
        for condition, r in by_condition.items():
            answer = cell[F.persona_code(C.CONDITIONS[condition])]
            assert [ids[i] for i in answer["list"]] == r["ranking"]
            assert [ids[i] for i in cell["order"]] == r["order"]
            assert (answer["says"], answer["why"]) == (r["key_trait"], r["rationale"])


@needs_node
def test_votes_credit_and_changes_match_python(data, tmp_path):
    page = run_js("""
    const out = {};
    for (const s of DATA.sources) for (const [u, user] of s.users.entries()) for (const [key, cell] of Object.entries(user.answers)) {
      const id = f => user.films[f].id, start = DATA.agents.map(a => ({ on: true, code: a.code }));
      const joint = tally(ballotsOf(cell, start)), panels = {};
      for (let mask = 1; mask < 16; mask++) {
        const panel = start.map((a, i) => ({ ...a, on: !!(mask >> i & 1) }));
        panels[mask] = tally(ballotsOf(cell, panel)).top.map(id);
      }
      const changes = singleChanges(user, start).map(c => ({ kind: c.kind, agent: c.agent, slot: c.slot, top: tally(ballotsOf(cell, c.panel)).top.map(id) }));
      out[`${s.id}-${u}-${key}`] = {
        order: joint.order.map(f => [id(f), joint.points[f], joint.ranks[f]]), panels, changes,
        credit: credit(ballotsOf(cell, start)),
        parts: DATA.agents.map(a => sentenceParts(cell, a.code)),
        rbo: rbo(cell["0000"].list, cell["1000"].list),
      };
    }
    console.log(JSON.stringify(out));""", data, tmp_path)
    assert len(page) == 32
    for recommender in ("als", "content"):
        score = "als_score" if recommender == "als" else "content_score"
        cells, films = saved(recommender)
        for (s, o, w), by_condition in cells.items():
            js = page[f"{recommender}-{s}-{w}{o}"]
            lists = {c: r["ranking"] for c, r in by_condition.items()}
            tie = {m: f[score] for m, f in films[s].items()}
            agents = {a: lists[a] for a in F.AGENTS}
            expected = explain_cell(lists, films[s])
            assert [row[:2] for row in js["order"]] == [[r["movie_id"], r["points"]] for r in expected["borda"]]
            for (_, _, ranks), row in zip(js["order"], borda(agents, tie)):
                assert {F.AGENTS[int(i)]: rank for i, rank in ranks.items()} == row["ranks"]
            for mask, top in js["panels"].items():
                some = {a: agents[a] for i, a in enumerate(F.AGENTS) if int(mask) >> i & 1}
                assert top == joint_top(some, tie)
            assert dict(zip(F.AGENTS, js["credit"])) == pytest.approx(expected["agent_shapley"])
            assert js["rbo"] == pytest.approx(rbo(lists["reference"], lists["flip_niche"]))
            for agent, parts in zip(F.AGENTS, js["parts"]):
                assert {C.SLOTS[p["slot"]]: p["part"] for p in parts} == pytest.approx(
                    attribute_shapley(lists, agent, disagreement))

            kinds = [c["kind"] for c in js["changes"]]
            assert kinds.count("off") == 4 and kinds.count("flip") == 10
            for c in js["changes"]:
                changed = dict(agents)
                agent = F.AGENTS[c["agent"]]
                if c["kind"] == "off":
                    del changed[agent]
                else:
                    spec, slot = dict(C.CONDITIONS[agent]), C.SLOTS[c["slot"]]
                    spec[slot] = next(v for v in C.ATTRIBUTES[slot] if v != spec[slot])
                    changed[agent] = lists[next(k for k, v in C.CONDITIONS.items() if v == spec)]
                assert c["top"] == joint_top(changed, tie)


PROMPTS_JS = """
const out = {};
for (const s of DATA.sources) for (const [u, user] of s.users.entries()) for (const [key, cell] of Object.entries(user.answers))
  for (const code of Object.keys(cell).filter(k => /^[01]+$/.test(k))) out[`${s.id}-${u}-${key}-${code}`] = promptText(s, user, key, code, DATA.slots);
console.log(JSON.stringify(out));"""


@needs_node
def test_the_page_shows_the_exact_prompts(data, tmp_path):
    page = run_js(PROMPTS_JS, data, tmp_path)
    assert len(page) == 2 * 16 * 8
    for recommender in ("als", "content"):
        for (s, o, w), by_condition in saved(recommender)[0].items():
            for condition, r in by_condition.items():
                if isinstance(C.CONDITIONS[condition], dict):
                    assert page[f"{recommender}-{s}-{w}{o}-{F.persona_code(C.CONDITIONS[condition])}"] == r["prompt"]


@needs_node
def test_32m_answers_join_the_page_when_they_exist(data, tmp_path):
    assert F.sources_32m(tmp_path / "nothing-here") == [] and not (tmp_path / "nothing-here").exists()

    class FakeLLM:
        model_id, constrained = "fake", True

        def generate(self, messages, schema=None, max_new_tokens=200):
            ids = schema["properties"]["ranking"]["items"]["enum"]
            ids = ids[len(messages[1]["content"]) % 10:][:10]
            text = json.dumps({"ranking": ids, "rationale": "stand-in", "key_trait": "none"})
            return {"text": text, "prompt_tokens": 1, "output_tokens": 1, "seconds": 0.0, "constrained": True}

    for run, repeats in (("trial1", [6]), ("trial2", [6]), ("trial4_ratings", [6, 8])):  # one source for each model, never the letters
        run32m.run(run32m.arguments([run, "--model", "fake", "--out", str(tmp_path), "--no-mlflow"]), lambda model: FakeLLM())
        sources = F.sources_32m(tmp_path)
        assert [[len(u["answers"]) for u in s["users"]] for s in sources] == [[n] for n in repeats]
    small, source = sources
    assert (small["model"], small["of"], source["model"], source["of"]) == (C.MODEL_ID, None, C.FINAL_MODEL_ID, small["id"])
    codes = {"".join(bits) for bits in itertools.product("01", repeat=4)}
    assert all(set(cell) == codes | {"order", "none", "neutral"} for cell in source["users"][0]["answers"].values())

    prompts = run_js(PROMPTS_JS, {**data, "sources": [source]}, tmp_path)
    records = [json.loads(line) for line in (tmp_path / "trial4_ratings.jsonl").read_text(encoding="utf-8").splitlines()]
    checked = 0
    for r in records:
        if r["levels"]:
            key = f"ml32m-9b-0-{r['wording']}{r['order_idx']}-{F.persona_code(r['levels'])}"
            assert prompts[key] == r["prompt"]
            checked += 1
    assert checked == 128 and (small["ratings"], source["ratings"]) == (False, True)
    assert "| rated by {n0} viewers" in source["prompts"]["A"]


def test_titles_cannot_break_out_of_the_page(data):
    evil = json.loads(json.dumps(data))
    evil["sources"][0]["users"][0]["films"][0]["title"] = "</script><script>alert(1)</script> (1999)"
    assert "</script><script>alert(1)" not in F.render(evil)
