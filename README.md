# explainable-multi-agent-recommender
final project for High Tech
# Explainable Multi-Agent Recommender

A research pilot exploring how AI agents with different recommendation priorities can collaboratively refine movie recommendations and explain their final choices.

## Project Goal

The pilot investigates how agent priorities affect movie selection, agreement, and recommendation explanations.

The planned pipeline uses an Alternating Least Squares (ALS) recommender to generate 20 candidate movies for a user. AI agents then evaluate these candidates and discuss their choices to produce a final list of 10 movies.

## Recommendation Pipeline

1. Prepare MovieLens ratings and movie metadata.
2. Train an ALS recommendation model.
3. Generate the top 20 candidate movies for a selected user.
4. Ask each agent to evaluate the same candidates independently.
5. Run a structured discussion between the agents.
6. Select the final top 10 movies and record the reasoning.
7. Compare the final list with the original ALS ranking and individual agent rankings.

## Agent Roles

The initial pilot considers three agent roles:

| Agent | Main priority |
| --- | --- |
| Neutral | Prioritize alignment with the user's observed preferences. |
| Niche | Favor less popular movies that remain relevant to the user. |
| Novelty | Favor relevant movies that introduce variety beyond the user's viewing history. |

These roles are experimental instructions. Their definitions and scoring rules will be documented before evaluation.

Agents work from the supplied user history, candidate list, and available metadata. The user does not need to participate in the discussion.

## Research Questions

- How do different agent priorities affect movie rankings?
- How does discussion change the agents' initial selections?
- What trade-offs emerge between preference alignment, popularity, and novelty?
- How does the final selection compare with the ALS baseline?
- Are the explanations consistent with the supplied evidence and selection rules?

## Evaluation Plan

The pilot will compare:

- The original ALS top 10.
- Each agent's independent top 10.
- The final top 10 selected after discussion.

Planned evaluation includes:

- Ranking overlap and changes.
- Recommendation accuracy using held-out interactions.
- Item popularity and novelty.
- Diversity within the selected list.
- Explanation consistency and evidence support.
- Model calls, token usage, and runtime.

Exact metrics and experimental settings will be specified before running the evaluation.

## Reproducibility

Each experiment should record:

- Dataset version and data split.
- Selected user IDs and candidate movie IDs.
- ALS parameters and random seed.
- Language model name and generation settings.
- Agent prompts and their versions.
- Initial rankings, discussion messages, and final selections.
- Evaluation results and execution costs.

## Data and Credentials

MovieLens data should be obtained from its official source and used according to its usage terms.

Do not commit API keys, credentials, or private user data. Keep secrets in environment variables and exclude local data files and generated experiment outputs from version control where appropriate.

## Pilot (week 1)

The first pilot from the project brief: one local Hugging Face model, 20 candidate
movies, two personas that differ in one attribute (mainstream vs niche), top-10 as
JSON, 3 runs per persona with the candidates shuffled, overlap measured with
Jaccard@10 and RBO. Explanation and results: [PILOT.md](PILOT.md).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # CPU-only machine: see the torch note inside the file
python -m pilot.download_data       # MovieLens 1M from GroupLens, MD5-checked, into data/ (git-ignored)
pytest                              # metrics, JSON parsing, personas, candidates
python -m pilot.run                 # 6 model calls -> results/pilot/runs.jsonl
python -m pilot.analyze             # overlap tables -> results/pilot/summary.md
```

| File | What it does |
| --- | --- |
| `pilot/data.py` | Loads MovieLens 1M, popularity = number of ratings, picks the 20 candidates |
| `pilot/personas.py` | The persona template, the two levels, and the exact prompt |
| `pilot/llm.py` | Runs the model with `transformers`, greedy decoding, thinking off |
| `pilot/parsing.py` | Checks each answer: valid JSON, 10 distinct ids, all from the list |
| `pilot/metrics.py` | Jaccard@10 and Rank-Biased Overlap |
| `pilot/run.py` / `pilot/analyze.py` | The experiment loop and the analysis |

## Project Status

Initial pilot setup. This README describes the intended design; implementation and experimental results will be added as development progresses.

## Team

- Ahmad Shaban
- Ward Elias
- Eden Abu-Hashim
