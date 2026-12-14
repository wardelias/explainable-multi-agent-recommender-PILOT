# explainable-multi-agent-recommender
final project for High Tech
# Explainable Multi-Agent Recommender

A research project on explainable multi-agent recommendation: several LLM agents that differ
only in a short persona re-rank the same movie candidates, a transparent rule in code combines
their lists, and every explanation is backed by counterfactual runs.

## Project Goal

Measure how single persona attributes change an agent's movie ranking, combine several agents
into one top-10 without any hidden negotiation, and explain the result in a way that can be
checked (counterfactual and faithful).

## Recommendation Pipeline

1. Prepare MovieLens ratings and movie metadata (popularity percentiles, user quartiles, film embeddings).
2. A recommender proposes 20 candidates for a seed user: 10 popular + 10 long-tail
   (final project: ALS on MovieLens 32M; pilot: a content score on MovieLens 1M).
3. Each agent re-ranks the same candidates **independently** and returns its top-10 as JSON
   (ranking, rationale, key trait). Agents never see each other's answers.
4. A Borda count in code combines the agents' lists into the joint top-10 (ties broken by the
   recommender score). There is no discussion step: if agents read each other's answers, a change
   could no longer be attributed to one persona attribute, and the Shapley values over agents
   would lose their meaning.
5. The explanation module fills a template (no LLM) with Borda points, the Shapley value of each
   agent, and counterfactual runs in which one persona sentence was flipped.
6. Compare the joint list with the recommender's ranking, each agent's list and a no-persona agent.

## Agents and Persona Attributes

All agents use the same model, system prompt, history, candidates and task text. They differ
only in a first-person taste block of four sentences: three attributes and one placebo.

| Attribute | Level A | Level B |
| --- | --- | --- |
| Popularity | I mostly watch well-known, widely popular films. | I mostly watch little-known, rarely seen films. |
| Breadth | My taste spans many different genres and styles. | My taste stays within a few genres and styles. |
| Novelty | I prefer films similar to what I usually watch. | I like trying films unlike what I usually watch. |
| Placebo | My favourite colour is blue. | My favourite colour is green. |

The four demo agents combined by Borda:

| Agent | Popularity | Breadth | Novelty |
| --- | --- | --- | --- |
| Reference | mainstream | broad | similar |
| Hidden-Gem Explorer | niche | broad | different |
| Genre Loyalist | mainstream | narrow | different |
| Deep-Cut Fan | niche | narrow | similar |

Controls: a no-persona agent (no taste block; shows the model's default lean) and a neutral
persona (four sentences of the same length with no taste information).

## Research Questions

- H1: does flipping one real attribute change the list more than the noise floor (same persona,
  other candidate order), while flipping the placebo does not?
- H2: which attribute changes the list the most?
- H3: does a flip matter more when the persona already has a distinctive trait?
- H4: do niche personas get less popular films, and how far compared with the gap between real users?
- H5 (stretch): does the trait an agent says drove its ranking match the attribute that changed it?

## Evaluation Plan

- Per list: mean popularity percentile, genre spread, distance from the user's history.
- Per pair: 1 - RBO, Jaccard@10, popularity shift.
- Manipulation checks first, then permutation tests (Holm-corrected), regression, bootstrap
  confidence intervals, and an equivalence test (TOST) for the placebo.
- Baselines: the recommender's own ranking and the no-persona agent.
- Faithfulness checks on the explanations, plus model calls, latency and parse failures.

## Reproducibility

Each experiment should record:

- Dataset version and data split.
- Selected user IDs and candidate movie IDs.
- Recommender parameters and random seeds (data, candidate order).
- Language model name and generation settings.
- Agent prompts and their versions.
- Every agent call: prompt, raw output, parse status, latency (MLflow + JSONL).
- Each agent's ranking and the joint Borda top-10.
- Evaluation results and execution costs.

## Data and Credentials

MovieLens data should be obtained from its official source and used according to its usage terms.

Do not commit API keys, credentials, or private user data. Keep secrets in environment variables and exclude local data files and generated experiment outputs from version control where appropriate.

## Pilot

A small version of the full design above, on MovieLens 1M with the 4B development model on CPU:
10 conditions (Reference, one flip per attribute including the placebo, the 3 other demo agents,
no persona, neutral persona) x 2 candidate sets x 4 candidate orders x 2 prompt wordings
= 160 agent calls. What it does and how, and the results: [PILOT.md](PILOT.md).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # CPU-only machine: see the torch note inside the file
python -m pilot.download_data       # MovieLens 1M from GroupLens, MD5-checked, into data/ (git-ignored)
pytest                              # personas, prompts, schema, Borda, Shapley, metrics
python -m pilot.data                # data prep -> results/pilot/candidate_sets.json
python -m pilot.run                 # 160 calls -> results/pilot/runs.jsonl (+ MLflow); resumes if stopped
python -m pilot.run --determinism   # re-run one cell, check the answers are identical
python -m pilot.analysis            # statistics -> results/pilot/summary.md
python -m pilot.demo_graph          # LangGraph demo: 4 agents -> Borda -> explanation
python -m pilot.app                 # Gradio UI on http://127.0.0.1:7860
```

| File | What it does |
| --- | --- |
| `pilot/config.py` | Every fixed choice: model, attribute sentences, conditions, grid, seeds |
| `pilot/data.py` | Data prep: popularity percentiles, user quartiles, embeddings, seed users, 20 candidates |
| `pilot/personas.py`, `pilot/prompts.py` | Persona builder and the two board prompt wordings |
| `pilot/schema.py` | The `AgentOutput` contract: JSON schema + Pydantic validator |
| `pilot/llm.py`, `pilot/agent.py` | The shared model (Outlines-constrained JSON, greedy) and an agent with up to 2 retries |
| `pilot/run.py`, `pilot/tracking.py` | Experiment loop; JSONL results store + MLflow logging |
| `pilot/metrics.py` | Jaccard@10, RBO, popularity, genre spread, distance from history |
| `pilot/decision.py`, `pilot/explain.py` | Borda, Shapley over agents and over persona sentences, template explanation |
| `pilot/analysis.py` | Manipulation checks, noise floor, H1-H5, counterfactual table, faithfulness checks |
| `pilot/demo_graph.py`, `pilot/app.py` | LangGraph demo pipeline and Gradio UI |
| `pilot/v1/` | The first, most basic pilot (mainstream vs niche, 3 orders), kept for reference |

## Project Status

Pilot done (14 Dec 2026, 160 calls, all valid; see [PILOT.md](PILOT.md)). Headline: only the niche sentence changes the list more than a placebo sentence does (popularity -13.7 percentile points); candidate order is a large source of noise; the model's stated reasons do not track what changed, so explanations are built from counterfactual runs. PILOT.md section 7 lists the design changes this suggests. The full experiment (MovieLens 32M, ALS, the 16-persona factorial on a 9B model) is next.

## Team

- Ahmad Shaban
- Ward Elias
- Eden Abu-Hashim
