# Explainable Multi-Agent Recommender

A research project on explainable multi-agent recommendation: several LLM agents that differ
only in a short persona re-rank the same movie candidates, a transparent rule in code combines
their lists, and every explanation is backed by counterfactual runs.

![The pilot's web page: four agents and their joint top 10](docs/screenshot.png)

## See the pilot

Download the project and double-click [docs/index.html](docs/index.html). The page needs no
installation, no server and no model. Pick a user, switch agents off, change one sentence of
a taste, and see which films move, why, and how that compares with simply asking again. For the
32M user you can also switch to the bigger language model.

`python -m pilot.app` opens the same page in Gradio, with a second tab for the raw tables.
To give it a public link, the repository owner can turn on GitHub Pages: Settings, Pages,
deploy from branch `main`, folder `/docs`.

After new model answers arrive, `python -m pilot.frontend` rebuilds the page. It shows only
saved answers: switching an agent off counts the votes again, and changing a sentence loads the
answer the model gave to that persona. `tests/test_frontend.py` checks its results against
the Python modules for every saved repeat.

## Pilot results

**[Read the corrected pilot analysis and V1–V4 run guide](PILOT_REVIEW.md)**

The original run logs and historical summaries are preserved. The guide reports the
matched permutation tests and the position check. The content and ALS grids each have 160
real model responses. The two balanced grids have not been run. The default protocol
reproduces the content grid.

**MovieLens 1M pilot** · [Compare the two candidate lists](results/pilot_als/ALS_comparison.md) ·
[Run ALS](#run-als) · [Original content experiment](PILOT.md)

The original 160 calls used content-based selection. The ALS extension includes two
trained candidate sets. Its 160 agent calls are in [results/pilot_als](results/pilot_als/summary.md);
see the [half-page summary](PILOT_SUMMARY.md).

## Project Goal

Measure how single persona attributes change an agent's movie ranking, combine several agents
into one top-10 without any hidden negotiation, and explain the result in a way that can be
checked (counterfactual and faithful).

## Recommendation Pipeline

1. Prepare MovieLens ratings and movie metadata (popularity percentiles, user quartiles, film embeddings).
2. A recommender proposes 10 popular and 10 long-tail films per user. Choose the
   original content score or implicit-feedback ALS on the same MovieLens 1M data.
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

## Run ALS

Open a terminal in the project root. To see both lists immediately, run the following
with Python 3.11 or 3.12. It uses only the standard library and the saved candidate files.

```bash
python -m pilot.compare_candidates
```

### First agent run

Use your existing pilot environment if available. On a new Windows installation,
create a virtual environment and activate it in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux, WSL or macOS use `python3 -m venv .venv` and `source .venv/bin/activate`.
With [uv](https://docs.astral.sh/uv/), `uv venv` and `uv pip install -r requirements.txt` do the same.
For a CPU-only machine see the first lines of [requirements.txt](requirements.txt)
before installing. Qwen downloads on first use if absent from the local cache.

```bash
python -m pip install -r requirements.txt
python -m pilot.run --recommender als --limit 10
python -m pilot.demo_graph --recommender als --replay
```

The first command after installation requests the ten conditions for user 336,
order 0, wording A. Replay uses the four demo votes and three matching changes
from that cell. It makes zero additional model calls. If a required response
failed validation, inspect the attempts in `results/pilot_als/runs.jsonl`.

### Complete the grid

```bash
python -m pilot.run --recommender als
python -m pilot.run --recommender als --determinism
python -m pilot.analysis --recommender als
python -m pilot.app --recommender als
```

The main grid resumes up to 160 records. The optional determinism check repeats
ten conditions separately. The analysis writes `summary.md` and `analysis.json`
under `results/pilot_als/`. Section 8 compares individual lists to ALS. Section 10
reports joint Borda agreement with ALS, including shared films, Jaccard and RBO.
The UI shows the tie-breaking scores. Add `--no-mlflow` to the runner for JSONL only.
Use `python -m pilot.tracking --recommender als` to rebuild tracking from JSONL.

Without `--recommender als`, commands use the original `results/pilot/` directory.
Each new record includes the recommender and a SHA-256 digest of the candidate file's
JSON content. Changing candidates after collecting answers requires a fresh run.
Before replacing a candidate file, archive all grids that depend on it.

### Refit the candidate generator

This step is optional because [the ALS candidates](results/pilot_als/candidate_sets.json)
are included. Run it before collecting answers to reproduce the training process.
The data command fetches MiniLM for the novelty metric if the embedding cache is empty.

```bash
python -m pilot.download_data
python -m pilot.data --recommender als
python -m pilot.compare_candidates
python -m pytest -q
```

### What ALS changes

1. [The solver](pilot/als.py) builds a sparse user-by-movie matrix. Ratings of 4 or 5
   count as positive, matching the pilot's definition of liked films. Each liked pair has
   confidence 10. Other pairs have preference zero and confidence 1. Every previously
   rated film is excluded from recommendations, including low ratings.
2. Alternating Least Squares (ALS) learns user vectors with movie vectors held fixed,
   then updates movie vectors using those users. A user's score for a movie is the dot
   product of their vectors. The model fits once for both seed users. The pilot uses
   64 factors, 15 iterations, regularization 0.1, seed 42 and one CPU thread.
   These are starting values. The [configuration](pilot/config.py) keeps the sampling seed at 7.
3. [Sampling](pilot/data.py) keeps films with at least 20 ratings and a learned vector.
   The popular pool starts at percentile 90 and the long-tail pool ends at percentile 50.
   Each pool's top 150 by ALS score is divided into ten bands. A seeded draw picks one
   per band. The ten highest ALS scores among these 20 form the recommender baseline.
4. The prompt shows the same five recent likes to all agents. Scores, popularity and
   group labels stay hidden. Tied Borda totals go to the higher ALS score, then the
   lower movie ID. Shapley and leave-one-out use that rule for every subset.
5. MiniLM cosine similarity still measures distance from history. ALS uses the full
   positive rating history, while the original scorer uses the five prompt films.
   This comparison measures how two recommendation pipelines change the choices
   available to the agents. Predictive accuracy would require held-out ratings.

Method references include [Hu, Koren and Volinsky (2008)](https://doi.org/10.1109/ICDM.2008.22),
the [implicit CPU solver](https://benfred.github.io/implicit/api/models/cpu/als.html)
and [GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/).

## MovieLens 32M data preparation

`python -m pilot.data32m` downloads ml-32m, trains ALS and writes 10 experiment lists and one
dry-run list to `results/data_ml32m/`, with each user's genre counts. The saved lists are
committed, so the step below does not need the download.

### Run the agents on the 32M lists

| Run | Users | Model | Film labels | Film orders | Calls |
|---|---|---|---|---|---:|
| `trial1`, 27 December | trial user | Qwen3.5-4B | C01 to C20 | 3 shuffled | 108 |
| `trial2`, 28 December | trial user | Qwen3.5-4B | A to T | 3 shuffled | 108 |
| `trial3`, 29 December | trial user | Qwen3.5-9B | C01 to C20 | 4 rotated | 144 |
| `trial4_ratings`, `trial4_no_genres`, `trial4_both`, 30 December | trial user | Qwen3.5-9B | C01 to C20 | 4 rotated | 3 x 144 |
| `experiment`, 30 and 31 December | ten users | Qwen3.5-9B, number of ratings shown | C01 to C20 | 4 rotated | 1,440 |

Every run has 16 personas (4 attributes x 2 levels), 2 controls and 2 wordings. The 9B model needs
about 20 GB of GPU memory, which does not fit on Colab's free T4. So
[the notebook](notebooks/run_32m.ipynb) runs on Kaggle with two T4s and explains how
([open it in Kaggle](https://www.kaggle.com/notebooks/welcome?src=https://github.com/wardelias/explainable-multi-agent-recommender-PILOT/blob/main/notebooks/run_32m.ipynb&accelerator=nvidiaTeslaT4)).
The same steps by hand, on a machine with a GPU:

```bash
pip install -r requirements.txt
python -m pilot.run32m trial4_ratings             # 144 calls; then trial4_no_genres and trial4_both
python -m pilot.analysis32m trial4_ratings        # describe the trial user
python -m pilot.compare_prompts                   # which model and which question for the experiment?
python -m pilot.run32m experiment                 # 1,440 calls, about 13 hours
python -m pilot.run32m experiment --determinism
python -m pilot.analysis32m experiment            # test the hypotheses over the ten users
```

Each answer is saved to `results/main_ml32m/` as a JSON line when it arrives and logged in MLflow,
and the same command resumes after a stop. The MLflow store works only on the computer that made
it. On another one, `python -m pilot.run32m trial3 --rebuild-mlflow` fills it from the JSON lines.
`--determinism` repeats 18 finished calls to compare the lists, and `--float16` repeats them with fp16
numbers instead of bf16.

**What the first two trials showed.** All 216 answers were valid, 36 of 36 repeated calls gave the
identical list, and a call took 24 seconds on a T4. But first place always went to one of the first
nine films in the shown list, as in all 320 pilot answers. A film that won in one film order never
won in another order that put it at places 10 to 20 (0 of 91 times). At places 1 to 9 it won again
264 of 341 times. The second trial tested whether the labels C01 to C20 cause this, by labelling the
films A to T. They do not: the result was the same, so the labels stay as on the board
([comparison](results/main_ml32m/ids_comparison.md)). The place in the list decides who comes first.
It hardly affects which ten films are chosen: each quarter of the list supplies 21% to 29% of them.
[Hou et al. (2024)](https://doi.org/10.1007/978-3-031-56060-6_24) report the same kind of position
bias for language models that rank films, and reduce it by asking several times with the candidates
in different orders and merging the lists.

**What changed because of that.**

- The film orders are rotated, as the pilot frame of the board proposed: four orders in which every
  film is once in each quarter of the list. This replaces the three shuffled orders of the
  experiment frame and the work plan, and means 1,440 calls instead of 1,080.
- The analysis repeats its main test with 1 - Jaccard, which asks only which ten films are chosen.
- A list that is shown to a user should add up the points over all four orders.

**What the third trial showed.** The bigger model, Qwen3.5-9B, gave 144 valid answers, and 18 of 18
repeated calls gave the identical list. But it hardly follows the popularity sentence. Told to like
little-known films instead of well-known ones, it replaced 1.25 of ten films, and the list did not
become less popular:

| Same user, same 20 films | 4B (`trial1`) | 9B (`trial3`) |
|---|---:|---:|
| Films of ten replaced by the popularity sentence | 3.15 | 1.25 |
| Change in popularity, percentile points | -8.7 | -0.1 |
| Films of ten that two of the four agents share | 6.4 | 9.0 |
| First places from places 10 to 20 of the list | 0 of 108 | 23 of 144 |
| Seconds per answer | 24 (one T4) | 31 (two T4s) |

With the 9B model the four agents nearly agree, so votes and explanations have little to show. Its own
reasons hide this. All 64 that it wrote for a taste in little-known films mention that taste, and 40 of
those lists start with one of the ten popular films. This is one user, so it may be different for others.

Two things may stand in the way. The question names the user's favourite genres, and every film shows
its genres, so genres are easy to follow. How popular a film is, the model has to guess, and
its guesses can differ from MovieLens: in some reasons *Memento* (53,658 ratings) counts as little-known
and *Descendants* (225 ratings) as a mainstream hit.

**What the fourth trial showed.** It asked the same 144 questions in three other ways: with the number of
ratings of each film (a check that the work plan already names), without the line about favourite genres,
and with both changes. All 432 answers were valid. The rule that picks the model and the question of the
experiment was written before the trial ([`pilot/compare_prompts.py`](pilot/compare_prompts.py)):

| Same user, same 20 films | 9B as it was | ratings shown | genres left out | both |
|---|---:|---:|---:|---:|
| Films of ten replaced by the popularity sentence | 1.25 | 7.12 | 5.89 | 9.05 |
| Films of ten replaced by the genres sentence | 0.70 | 0.98 | 1.34 | 0.11 |
| Films of ten replaced by the favourite colour (placebo) | 0.48 | 0.47 | 0.69 | 0.05 |
| Change in popularity, percentile points | -0.1 | -37.1 | -22.3 | -49.0 |
| Films of ten that two of the four agents share | 9.0 | 4.9 | 5.5 | 3.9 |

All three pass the rule, so the experiment takes the first one, which keeps every part of the question:
**the 9B model, with the number of ratings shown** ([comparison](results/main_ml32m/prompts_comparison.md)).

**What to watch.** With the number shown, the popularity sentence works largely as a sort by that number:
on average 8.1 of the ten films of a well-known persona are among the ten most rated of the 20, and 8.7 of
a little-known persona among the ten least rated (chance: 5). The other sentences move the list little. The
genres sentence replaces 0.98 films and the new-things sentence 0.70, against 0.47 for the colour. This is
one user. The experiment tests each sentence over ten users.

**What the experiment showed.** All 1,440 answers were valid, and 18 of 18 repeated calls gave the
identical list. It ran in two Kaggle sessions ([summary](results/main_ml32m/experiment_summary.md)).

| Sentence | Films of ten replaced | Extra distance over order noise | What happened |
|---|---:|---:|---|
| Popularity (well-known to little-known) | 7.2 | 0.522 | followed: popularity fell 41.1 percentile points, for 10 of 10 users |
| Genres (many to few) | 0.6 | 0.003 | not followed: the lists did not get narrower (p 0.246) |
| New things | 0.6 | 0.002 | followed, but barely (distance from history +0.001) |
| Favourite colour (placebo) | 0.3 | 0.000 | no effect |

- **The explanations.** Undoing a sentence that an explanation blames moved the list back 175 of 196
  times. The trait that an agent names says nothing: agents named the popularity taste in 1,250 of
  1,280 lists, whatever moved them (no better than habit, p 1.000). The counterfactual is the evidence,
  not the model's own reason.
- **What the popularity sentence does.** It works largely as a sort by the number of ratings shown:
  8.8 of the ten films of a well-known persona are among the ten most rated of the 20, and 8.1 of a
  little-known persona among the ten least rated (chance: 5).
- **The four agents differ.** The Hidden-Gem Explorer and the Deep-Cut Fan share 1.6 and 2.2 films with
  the recommender's own top 10, the other two 8.9 and 8.8.
- **Place in the prompt** still matters for first place: 59% of first places went to the first five films
  shown. The rotated orders give every film the same turn there.

**What changed since the 1M pilot.** Four proposals from the pilot are in: the format line has no
example IDs, an agent may write 400 characters of rationale instead of 200, each sentence is
judged against the placebo, and interactions are reported. The shared part of the prompt also
names the user's top 3 genres among films rated 4 or higher (IMAX left out), as the work plan
asks. Titles such as `Hunt, The (Jagten)` read `The Hunt (Jagten)`.

**Still open.**

- Two of the three taste sentences hardly move the lists, so only the popularity taste has much to
  explain. Whether to reword them, or to report this as a result, is for the team and the supervisors.
- The interface, then the usability test.

[The analysis](pilot/analysis32m.py) was written before any 32M answer existed, so its tests
were not chosen after seeing results. The changes above came after the first two trials and before
the experiment. The user is the unit: each effect is averaged inside a user first, then tested over
the ten users with an exact paired permutation test and Holm correction. It writes
`experiment_summary.md` and `experiment_counterfactuals.csv`, the counterfactual table of the
board: one row for every two lists that differ in one sentence.

**Data licence.** The candidate lists are derived from MovieLens 32M and shared under that
dataset's conditions: research use, no commercial use without permission, and no suggestion
that GroupLens endorses this project. Publications cite F. M. Harper and J. A. Konstan (2015),
[doi:10.1145/2827872](https://doi.org/10.1145/2827872). The dataset's README has the full terms.

## Original pilot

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
| `pilot/als.py` | Learns collaborative preferences from positive MovieLens ratings |
| `pilot/experiment.py` | Freezes candidate files and checks the recommender and ranking |
| `pilot/compare_candidates.py` | Compares both sets and distances before agent calls |
| `pilot/personas.py`, `pilot/prompts.py` | Persona builder and the two board prompt wordings |
| `pilot/schema.py` | The `AgentOutput` contract: JSON schema + Pydantic validator |
| `pilot/llm.py`, `pilot/agent.py` | The shared model (Outlines-constrained JSON, greedy) and an agent with up to 2 retries |
| `pilot/run.py`, `pilot/tracking.py` | Experiment loop; JSONL results store, MLflow logging, LangGraph traces |
| `pilot/metrics.py` | Jaccard@10, RBO, popularity, genre spread, distance from history |
| `pilot/decision.py`, `pilot/explain.py` | Borda, Shapley over agents and over persona sentences, template explanation |
| `pilot/analysis.py` | Manipulation checks, noise floor, H1-H5, counterfactual table, faithfulness checks |
| `pilot/demo_graph.py`, `pilot/app.py` | LangGraph demo pipeline and Gradio UI |
| `pilot/frontend.py`, `pilot/frontend.html` | Builds the web page `docs/index.html` from the saved answers |
| `pilot/data32m.py`, `pilot/run32m.py`, `pilot/analysis32m.py` | MovieLens 32M: candidate lists, agent runs, analysis |
| `pilot/compare_ids.py` | Compares trials 1 and 2: films labelled C01 to C20 or A to T |
| `pilot/compare_prompts.py` | Compares trials 1, 3 and 4 and picks the model and the question of the experiment |
| `notebooks/run_32m.ipynb` | The 32M runs on Kaggle, the full experiment included |
| `pilot/v1/` | The first, most basic pilot (mainstream vs niche, 3 orders), kept for reference |

## Project Status

The [original pilot](PILOT.md) recorded 160 valid content-based calls on 14 December 2026.
Its niche sentence reduced popularity by 13.7 percentile points. The ALS candidate
sets were generated separately on 16 December, and their 160 agent calls ran on 26 December.

The MovieLens 32M experiment ran on 30 and 31 December: 1,440 valid answers from ten users (see "What
the experiment showed" above). Next are the team's reading of the results and the interface.

## Team

- Ahmad Shaban
- Ward Elias
- Eden Abu-Hashim
