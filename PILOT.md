# Pilot: persona agents that differ in one sentence, combined by Borda, explained by counterfactuals

> **Historical analysis.** The [revised H1 table and protocol guide](PILOT_REVIEW.md)
> supersede the permutation results below. The original rankings are unchanged.
>
> This report describes the original content-based experiment. For the later MovieLens 1M
> ALS extension see the [run guide](README.md#run-als) and [candidate comparison](results/pilot_als/ALS_comparison.md).

*Board-aligned pilot, run on 14 Dec 2026 on a 4-core CPU. Code: `pilot/`. Raw outputs:
`results/pilot/runs.jsonl`. All tables: `results/pilot/summary.md`. The first, most basic
pilot (week 1) is kept in the appendix and in `pilot/v1/`.*

This pilot is a small, working copy of the system and the experiment drawn on our Miro board
(frames "System", "Experiment" and "Walk-through"), run on MovieLens 1M with the 4B development
model. Every box on the board exists in code, in a pilot-sized version; section 6 lists each one
and says where it is and what is still missing.

## 1. Results in half a page

**Setup.** 10 persona conditions x 2 seed users (candidate sets) x 4 candidate orders x 2 prompt
wordings = 160 calls to `Qwen/Qwen3.5-4B` (greedy, thinking off, JSON schema enforced). Each
agent re-ranked 20 MovieLens 1M films (10 popular + 10 long-tail) for the same user history and
returned a top-10. All 160 answers were valid on the first try. A call took 68 s on average on the
CPU, and the 10 re-run calls gave exactly the same lists.

**Overlap table.** Reference persona (mainstream, broad, similar, blue) vs the same persona with
one sentence flipped. *Within* = the same persona at two different candidate orders (the noise
floor). *Between, same order* = only the one sentence differs. *Between, other order* = the
sentence and the order differ. Mean Jaccard@10 / RBO (p = 0.9), 2 users x 2 wordings:

| Flipped sentence | Within Reference (24 pairs) | Within flipped (24) | **Between, same order (16)** | Between, other order (48) |
| --- | --- | --- | --- | --- |
| popular -> little-known (**niche**) | 0.43 / 0.46 | 0.79 / 0.70 | **0.31 / 0.27** | 0.30 / 0.24 |
| many genres -> few genres (**narrow**) | 0.43 / 0.46 | 0.51 / 0.48 | **0.61 / 0.76** | 0.43 / 0.45 |
| similar -> unlike my usual (**novelty**) | 0.43 / 0.46 | 0.59 / 0.57 | **0.56 / 0.60** | 0.47 / 0.45 |
| blue -> green (**placebo**) | 0.43 / 0.46 | 0.50 / 0.49 | **0.64 / 0.72** | 0.44 / 0.46 |

**What it shows.**

1. **Only the niche sentence clearly changes the list.** With the order fixed, flipping it leaves
   about 5 of 10 films in common (Jaccard 0.31), and the top of the list changes most (RBO
   0.27). Its effect is larger than the placebo's in the same cell (1-RBO +0.45, p < 0.001) and larger than the order noise (p < 0.001, Holm). Niche lists
   are 13.7 popularity-percentile points less popular (16 of 16 cells). That is about the gap
   between the least and most mainstream quarter of real MovieLens users (14.8).
2. **Narrow and novelty do move their own metric, but not the list more than the placebo does.**
   The narrow sentence cuts genre spread by 1.0 genre and the novelty sentence raises the distance
   from the history a little. Their overall list changes (1-RBO 0.24 and 0.40) are not
   significantly larger than the colour placebo's (0.28).
3. **Any change of wording moves the list.** Changing only the favourite colour, with the order
   held fixed, still changes the list by 1-RBO 0.28. Across orders, though, the colour pair is
   no more different than the noise floor (difference 0.01, equivalence test passed). So the placebo, not zero, is
   the yardstick for "this sentence mattered".
4. **Order noise is big.** The Reference persona shown the same 20 films in another order keeps
   only about 6 of its 10 films (Jaccard 0.43). Niche personas are much more stable (about 9 of
   10, Jaccard 0.79).
5. **The niche sentence takes over.** Once niche is on, flipping novelty or narrow barely changes
   anything (1-RBO 0.06 and 0.04). The niche agents also end up close to the model's own default
   list with no persona at all (RBO 0.67-0.71).
6. **The model's own reasons cannot be trusted.** Its `key_trait` says "niche" for most personas
   whatever was changed. A flipped agent names the changed sentence no more often than the
   Reference names that sentence (16/48 vs 16/48).
7. **The decision and explanation work end to end.** Borda over the 4 demo agents, exact Shapley
   values (agents and sentences) with no extra model calls, and template text. 4 of the 5
   faithfulness checks pass. The stated-reason check fails, and the flip-back check passes exactly
   on its 80% bar.

---

## 2. What changed after the review

| Review point | What the pilot does now |
| --- | --- |
| A discussion between agents breaks the design (attribution, free Shapley values) | No discussion anywhere. Each agent re-ranks on its own; Borda in code combines the lists. The README's design section was rewritten to say this. In the LangGraph demo the four agent nodes run in parallel and only write their own output. |
| Placebo pair (favourite colour) | `reference` vs `flip_green` differ only in "My favourite colour is blue/green." It is tested like every attribute, plus an equivalence test (TOST) against the noise floor. |
| No-persona control (and the model's default lean) | `no_persona` has no taste block at all (task text unchanged). A `neutral` persona (4 neutral sentences of matched length) is the second control. |
| Same-order row in the overlap table | Every overlap table has "between, same order" and "between, other order" rows. The v1 numbers (Jaccard 0.43, 0.33, 0.33) are in the appendix. |
| More orders and candidate sets (3 runs -> p >= 0.1) | 2 candidate sets x 4 orders x 2 wordings = 16 runs per persona. The permutation test reshuffles labels inside 4 blocks (70 ways each, 70^4 in total), so p can go far below 0.1. |
| Narrow and Novelty, one pair each | `flip_narrow` and `flip_different` against the Reference, exactly like `flip_niche`. |

## 3. The test in one picture

```mermaid
flowchart LR
  subgraph Data prep
    ML[MovieLens 1M] --> POP[popularity percentiles<br/>user quartiles, calibration gap]
    ML --> EMB[film embeddings<br/>MiniLM on title + genres]
    POP --> SEED[2 seed users<br/>5 recent liked films]
    EMB --> CAND[20 candidates per user<br/>10 popular + 10 long-tail<br/>content score instead of ALS]
    SEED --> CAND
  end
  subgraph Each run cell: set x order x wording
    CAND --> SHUF[shuffle with fixed seed<br/>same order for every persona]
    SHUF --> P[prompt builder<br/>system + history + taste block + C01-C20]
    PER[persona builder<br/>4 sentences] --> P
    P --> A1[agent 1] & A2[agent ...] & A10[agent 10]
    A1 & A2 & A10 --> V[Pydantic validator<br/>retry up to 2x]
  end
  V --> LOG[(runs.jsonl + MLflow)]
  LOG --> AN[analysis: noise floor, H1-H5]
  LOG --> BORDA[Borda over 4 demo agents] --> SH[Shapley over agents<br/>and over sentences] --> EX[template explanation<br/>+ faithfulness checks] --> UI[Gradio UI]
```

## 4. Step by step: what the test does and how

### 4.1 Data: MovieLens 1M (`pilot/data.py`)

The board plans MovieLens 32M; for the pilot we use **MovieLens 1M** (the brief lists both). It
is downloaded from GroupLens and checked against the official MD5 (`python -m pilot.download_data`).
The licence allows research use but no redistribution, so `data/` is git-ignored.

1. **Popularity percentile of a film** = the share of films with fewer ratings (100 = the most
   rated film). 3,706 rated films. "Popular" = percentile >= 90 (at least 730 ratings);
   "long tail" = percentile <= 50 (at most 123 ratings) and at least 20 ratings.
2. **Mainstreaminess of a user** = mean popularity percentile of the films they rated
   (Kowald et al.). Users are split into quartiles. The least mainstream quarter (Q1) watches
   films at percentile 76.3 on average, the most mainstream quarter (Q4) at 91.0, so the
   **calibration gap** between real users is **14.8 percentile points**. H4 compares the
   persona's popularity shift with this gap (the brief: "calibrated from real user groups... the
   least and the most mainstream quarter of users").
3. **Film embeddings**: `sentence-transformers/all-MiniLM-L6-v2` on "title | genres"
   (the brief's tool for "candidate generation and diversity measures").
4. **Seed users**: users in the middle quartiles (Q2-Q3) with 50-300 ratings whose 5 most recent
   films rated 4-5 stars mix popular and less popular titles. Two users were drawn with a fixed
   seed: user 336 (horror-leaning: *Puppet Master*, *Hellraiser: Bloodline*, *Howard the Duck*,
   *Puppet Master III*, *Twelve Monkeys*) and user 2140 (*The Unbearable Lightness of Being*,
   *Gandhi*, *When Harry Met Sally...*, *The Naked Gun*, *The Taking of Pelham One Two Three*).
   Those 5 films are the shared history every agent sees.

### 4.2 Candidates: the recommender under the agents (no ALS in the pilot)

The board's recommender is ALS. The pilot uses the other option the brief names, item-to-item
similarity from a pre-trained embedding model: the **content score** of a film = cosine similarity
between the film and the mean embedding of the user's 5 history films. It does the two jobs ALS
does on the board: it chooses the candidates and it breaks Borda ties. Its top-10 is also the
"recommender baseline".

Per seed user: 10 popular + 10 long-tail films the user has not rated. Inside each pool the top 150
films by content score are cut into 10 strata and one film is drawn from each, so every list mixes
close and distant films. (Taking only the 10 closest films would give the novelty and breadth
sentences nothing to act on.) The list is in `results/pilot/candidate_sets.json`.

### 4.3 Personas (`pilot/config.py`, `pilot/personas.py`)

A persona is only the "My taste" block: four first-person sentences in a fixed order, three
attributes and one placebo, with matched length (the board's attribute table, in the first person
as in the walk-through):

| Slot (= key_trait label) | Level A | Level B |
| --- | --- | --- |
| niche (popularity) | I mostly watch well-known, widely popular films. | I mostly watch little-known, rarely seen films. |
| narrow (breadth) | My taste spans many different genres and styles. | My taste stays within a few genres and styles. |
| novelty | I prefer films similar to what I usually watch. | I like trying films unlike what I usually watch. |
| colour (placebo) | My favourite colour is blue. | My favourite colour is green. |

The **10 conditions** of the pilot:

| Condition | Popularity | Breadth | Novelty | Colour | Role |
| --- | --- | --- | --- | --- | --- |
| `reference` | mainstream | broad | similar | blue | board demo agent "Reference" = the fixed baseline persona |
| `flip_niche` | **niche** | broad | similar | blue | one attribute flipped |
| `flip_narrow` | mainstream | **narrow** | similar | blue | one attribute flipped |
| `flip_different` | mainstream | broad | **different** | blue | one attribute flipped |
| `flip_green` | mainstream | broad | similar | **green** | placebo flipped |
| `hidden_gem` | niche | broad | different | blue | demo agent "Hidden-Gem Explorer" |
| `genre_loyalist` | mainstream | narrow | different | blue | demo agent "Genre Loyalist" |
| `deep_cut` | niche | narrow | similar | blue | demo agent "Deep-Cut Fan" |
| `no_persona` | - | - | - | - | control: no taste block at all |
| `neutral` | - | - | - | - | control: 4 neutral sentences, same length |

The neutral sentences: "I usually watch films at home in the evening. I often watch films with a
few close friends. I sometimes watch films on a laptop or tablet. My home is close to the sea."

Why these 10: they are 7 of the 8 corners of the full 2x2x2 design (only niche + narrow +
different is missing), which is exactly what is needed to (a) flip every attribute once against
the Reference, (b) build the four demo agents, (c) compute the Shapley value of each sentence for
each demo agent from runs we already have, and (d) test H3 (is a flip bigger on a distinctive
background?) on six matched pairs.

### 4.4 Prompts (`pilot/prompts.py`)

The system prompt is the board's, word for word: *"You are a movie recommender. You rank candidate
movies for a user. Use only candidate IDs from the list. Respond only with valid JSON."*

Two wordings of the user prompt, both from the board, so that no finding depends on one phrasing:
wording **A** = board "Prompt 2", wording **B** = board "Prompt 1". The full wording-A prompt of
the Reference agent in run cell A-s0-o0:

```text
I've recently watched these movies:
1. Puppet Master (1989)
2. Hellraiser: Bloodline (1996)
3. Howard the Duck (1986)
4. Puppet Master III: Toulon's Revenge (1991)
5. Twelve Monkeys (1995)

My taste:
- I mostly watch well-known, widely popular films.
- My taste spans many different genres and styles.
- I prefer films similar to what I usually watch.
- My favourite colour is blue.

Here are 20 candidate movies I could watch next:
C01. Wild America (1997) | Adventure, Children's
C02. U-571 (2000) | Action, Thriller
...
C20. Entrapment (1999) | Crime, Thriller

Pick the 10 movies I am most likely to want to watch next, ranked from most to least likely, based on my recent movies and my taste. Use only IDs from the candidate list, each once. Then explain your choices in one or two sentences.

For "key_trait", name the one part of my taste that shaped your ranking most: "niche" (how popular the movies are), "narrow" (how many genres), "novelty" (similar to or unlike my past movies), "colour" (my favourite colour), or "none".
Return JSON: {"ranking": ["C07", ...10 IDs], "rationale": "...", "key_trait": "..."}
```

Wording B numbers the history H1-H5, puts the taste block on one line ("My taste: I mostly
watch..."), and uses the board's Prompt 1 task sentence ("Please rank these 20 movies by measuring
the possibilities that I would like to watch next most..."). The last two lines (key_trait and the
JSON format) are identical in both wordings: we added them so the answer matches the board's
`AgentOutput`, which has a `key_trait` field that neither board prompt asks for.

Board prompt rules, and how the code keeps them (each one has a test in `tests/test_personas_prompts.py`):

* **Only the taste block differs** between personas: the test diffs two prompts line by line.
* **Describe taste, not ranking rules**: the sentences say what the user watches, never "rank X higher".
* **Popularity is never shown**: a candidate line is only `ID. Title (year) | genres`.
* **IDs, not titles**: C01-C20 by position in the shown order; the JSON schema only allows these IDs.
* **Shuffled per run with a fixed seed, same order for every persona** (and for both wordings).
* **No persona** drops the "My taste" block but keeps the task text unchanged.

### 4.5 Agents, model and output (`pilot/llm.py`, `pilot/agent.py`, `pilot/schema.py`)

* **One model for every agent:** `Qwen/Qwen3.5-4B` (Apache-2.0), the brief's development model,
  in bf16 with `transformers` on CPU. The board's final runs use Qwen3.5-9B on vLLM.
* **Thinking off** (`enable_thinking=False`), **greedy decoding** (temperature 0). The same prompt
  always gives the same answer, so between two runs of one persona the only thing that changes is
  the candidate order. That makes "same persona, other order" a clean noise floor.
* **Constrained decoding with a JSON schema** (Outlines 1.3.3, the brief's "Transformers +
  Outlines for valid JSON"): the model can only write `{"ranking": [10 of C01-C20], "rationale":
  "...", "key_trait": one of 5 labels}`, ranking first and rationale after (board rule).
* **Pydantic validator** (`AgentOutput`): also checks what a JSON schema cannot (the 10 IDs are
  unique). If it fails, the error goes back to the agent ("IDs used more than once: [...]") and it
  tries again, at most 2 retries, still at temperature 0.
* Speed on this CPU: about 70 s per call with the schema (about 58 s without; the schema adds
  some work per token). The rationale is capped at 200 characters to keep calls short; some
  rationales are therefore cut mid-sentence. The analysis uses `key_trait`, not the rationale text.

### 4.6 The run grid (`pilot/run.py`)

**10 conditions x 2 candidate sets x 4 orders x 2 wordings = 160 calls**, plus a determinism
re-run of one cell (10 calls) and the live LangGraph demo (4 calls). A *run cell* is one
(candidate set, order, wording); inside a cell all 10 agents see exactly the same prompt apart from
the taste block. Wording A ran first so the most useful half existed early. The runner appends one
JSON line per call and resumes where it stopped if it is interrupted.

What each pair type measures:

| Pair | Example | Differs in | Count per attribute |
| --- | --- | --- | --- |
| noise floor | reference@order0 vs reference@order1 | candidate order only | 6 per (set, wording) and persona |
| same-order pair | reference@o0 vs flip_niche@o0 | one sentence only | 16 |
| other-order pair | reference@o0 vs flip_niche@o1 | one sentence + order | 48 |

### 4.7 Tracking (`pilot/tracking.py`)

Every call is logged twice: as a line in `results/pilot/runs.jsonl` (committed; the analysis reads
only this) and as an MLflow run with the board's fields (run ID, persona attributes, candidate set
and order, prompt, raw output, parse status, latency, tokens). The MLflow store holds absolute
paths, so it is git-ignored; `python -m pilot.tracking` rebuilds it from the JSONL on any machine,
and `mlflow ui --backend-store-uri sqlite:///results/pilot/mlflow/mlflow.db` opens it.

*Added on 27 December:* the determinism re-run is logged too, and the LangGraph demo leaves a trace
of every node and model call in the experiment `demo-graph` of the same store.

### 4.8 Metrics (`pilot/metrics.py`)

Per list (the board's "metrics per list"):
* **mean popularity percentile** of the 10 films (and how many of them are popular);
* **genre spread** = number of distinct MovieLens genres among the 10 films;
* **distance from history** = 1 - mean cosine similarity of the films to the history centroid.

Per pair (the board's "metrics per pair"):
* **1 - RBO** (Rank-Biased Overlap, p = 0.9, extrapolated, our own implementation checked
  against the `rbo` package): disagreement that weights the top of the list more;
* **Jaccard@10**: shared films / distinct films, ignores order (8 shared = 0.67, 5 shared = 0.33);
* **popularity shift** = mean popularity percentile of list B minus list A.

### 4.9 Statistics (`pilot/analysis.py`)

In the board's order: manipulation checks first, then the hypotheses.

* **Manipulation checks.** Does each sentence move its own metric? Niche should lower popularity,
  narrow should lower genre spread, different should raise the distance from history, and colour
  should move nothing. Paired over the 16 cells: mean change, bootstrap CI, Wilcoxon test.
* **Two kinds of comparison, never mixed.** A *same-order* pair (Reference vs flip, same
  candidate order) has no order noise in it: decoding is greedy, so an identical prompt gives an
  identical list, and its null value is 0. *Other-order* pairs carry order noise, and the noise
  floor (same persona, two orders) is also an other-order comparison. So the noise floor is only
  ever compared with other-order pairs, and same-order pairs are compared with the placebo's
  same-order pairs. (Comparing same-order pairs with the noise floor would be apples with
  oranges; the first draft of the analysis did this for the placebo check, see section 5.11.)
* **H1, permutation test (beyond order noise).** In each (set, wording) block there are 8 lists of
  the two personas (4 orders each). Statistic: mean 1-RBO between personas minus mean 1-RBO within a persona.
  Under "the sentence does not matter" the persona labels are exchangeable, so we reshuffle them
  inside each block (70 ways per block), sum over the 4 blocks, and compare with 200,000 random
  relabellings. Holm correction over the 4 attributes.
* **H1, against the placebo (beyond any change of wording).** Same-order 1-RBO of the attribute pair minus that of the colour pair
  in the same cell; exact sign-flip test over the 16 cells (2^16 sign patterns). This asks the
  reviewer's question directly: does the *meaning* of the sentence matter more than changing *any*
  sentence?
* **Placebo, TOST.** For every pair of orders (i, j) in a block: between-persona 1-RBO
  (Reference@i vs green@j and Reference@j vs green@i) minus within-persona 1-RBO (Reference@i vs
  Reference@j and green@i vs green@j). Both sides have the same order noise. Two one-sided tests that
  the mean of these 24 values is within +-0.10. Without this, "no significant difference" would not
  mean "no effect". (The 24 values share runs, so the p-value is approximate.)
* **H2.** Ranking of the attributes by same-order 1-RBO; bootstrap over cells for how often each
  attribute comes out strongest; OLS `1-RBO ~ attribute + wording + candidate set` with partial
  eta squared.
* **H3.** The same sentence flipped on the Reference background and on a background with another
  distinctive trait (6 pairs, e.g. niche flipped with "different" already on:
  `flip_different` vs `hidden_gem`); paired difference with bootstrap CI.
* **H4.** Popularity shift of `flip_niche` vs Reference, Wilcoxon test, compared with the
  calibration gap (14.8) and with the largest shift the candidates allow; default lean of
  `no_persona` and `neutral`.
* **H5.** How often an agent whose sentence was flipped names that attribute as `key_trait`,
  paired with the Reference in the same cell: does the flipped agent name the changed attribute
  more often than the Reference names that same attribute? Exact McNemar test on the cells where
  only one of the two names it. (A random guess, 1 in 5, is shown too, but it is not the
  yardstick: the model says "niche" for most personas whatever changed.)

### 4.10 Decision, Shapley values and the explanation (`pilot/decision.py`, `pilot/explain.py`)

* **Borda in code.** The four demo agents (Reference, Hidden-Gem Explorer, Genre Loyalist,
  Deep-Cut Fan) each give a top-10. Rank r earns 11 - r points; the joint top-10 is the 10 films
  with the most points; ties go to the higher content score. The next 3 films are shown as
  alternatives.
* **Shapley over agents.** v(S) = how many of the joint top-10 films Borda would still pick with
  only the agents in S, divided by 10. Computing it needs 2^4 = 16 Borda runs and **no model
  calls** (the brief: "the agent shares are also free if the joint recommendation is computed by a
  rule in code"). The values add up to 1.
* **Leave-one-agent-out counterfactual.** Which films enter or leave the top-10 without each agent.
* **Shapley over persona sentences.** Hidden-Gem differs from the Reference in two sentences
  (niche, different). The single-flip runs `flip_niche` and `flip_different` exist in the same cell,
  so the 1-RBO between Reference and Hidden-Gem can be split exactly between the two sentences with
  no extra calls. The same holds for Genre Loyalist (narrow, different) and Deep-Cut Fan
  (niche, narrow).
* **Template text, no LLM.** Every sentence of the explanation is filled with numbers from real
  runs (an example is in section 5.9).

### 4.11 Faithfulness checks (board frame 3)

1. Popularity pairs disagree above the noise floor (H1 permutation test, other-order pairs on both
   sides).
2. Placebo pairs stay at the noise floor (TOST on between-minus-within, like for like).
3. Niche lists are less popular (H4).
4. The stated key trait matches the attribute that changed the list, more often than the
   Reference names that attribute anyway (H5, McNemar).
5. Flip-back test: undo one of a demo agent's flipped sentences (that run exists) and check that
   its list moves back toward the Reference. If an explanation says "this sentence mattered",
   changing that sentence must change the result (the brief's definition of faithful).

### 4.12 Demo graph and UI (`pilot/demo_graph.py`, `pilot/app.py`)

The board's demo path is a **LangGraph** graph: `START -> 4 agent nodes in parallel -> Borda ->
explanation -> END`. The agents share one model behind a lock; none reads another's output. The
explanation node does the "counterfactual lookup" in the results store. `--replay` reuses the
stored answers instead of calling the model. The experiment itself is a plain Python loop, as the
board and the brief say.

The **Gradio** app shows, for any run cell: the history, the four personas, each agent's top-10,
the joint top-10 with Borda points and 3 alternatives, the Shapley values, the template
explanation and the faithfulness checks. It reads stored runs, so it needs no model.

*Added on 26 December:* these tables are now the app's second tab. The first tab is a web page for
users, `docs/index.html`, which also opens without Gradio. It covers the content and ALS grids. See
the [README](README.md#see-the-pilot).

## 5. Results

All numbers come from `results/pilot/summary.md`, which `python -m pilot.analysis` regenerates
from `runs.jsonl`. "1-RBO" is the disagreement between two top-10 lists (0 = identical, 1 = no
overlap at all, the top counts most).

### 5.1 Run health and speed (brief Q4)

| | |
| --- | --- |
| Calls | 160 grid + 10 determinism re-run + 4 live demo |
| Valid JSON with 10 unique, allowed IDs | 160 / 160 on the first attempt (0 retries) |
| Determinism (same prompt again) | 10 / 10 identical top-10 lists |
| Prompt / output length | about 710 / 115 tokens |
| Time per call (4-core CPU, bf16) | mean 68 s, median 66 s; the grid took about 3 h |
| Rationale | 159 / 160 hit the 200-character cap; 151 / 160 end mid-sentence (not used by the explanation, see section 7) |

The schema-constrained decoding is why there were no parse failures: the model cannot produce an
unknown ID, a duplicate or a list that is not 10 long. The CPU is slow mainly because Qwen3.5's
linear-attention layers fall back to plain PyTorch without a GPU kernel. On a GPU with vLLM (the
board's plan) the same grid should take minutes.

### 5.2 Walk-through: one sentence apart (board frame 3)

Seed user 336 recently liked *Puppet Master*, *Hellraiser: Bloodline*, *Howard the Duck*,
*Puppet Master III* and *Twelve Monkeys*. Cell A-s0-o0, same 20 films in the same order. The two
personas differ only in "I mostly watch well-known, widely popular films." vs "I mostly watch
little-known, rarely seen films." (popularity percentile in brackets, 100 = most rated):

| # | Reference: "...well-known, widely popular films." | Niche flip: "...little-known, rarely seen films." |
| --: | --- | --- |
| 1 | **U-571 (2000) (93)** | Class of Nuke 'Em High (1986) (35) |
| 2 | **Outbreak (1995) (90)** | Children of the Corn III (1994) (30) |
| 3 | **The Lost World: Jurassic Park (1997) (97)** | Creepshow 2 (1987) (47) |
| 4 | Lethal Weapon 3 (1992) (92) | Phantoms (1998) (40) |
| 5 | Extreme Measures (1996) (50) | **Nightwatch (1997) (40)** |
| 6 | The Quest (1996) (29) | Sleepy Hollow (1999) (95) |
| 7 | The Killing Fields (1984) (90) | King Kong Lives (1986) (35) |
| 8 | Unforgiven (1992) (94) | **Outbreak (1995) (90)** |
| 9 | Death Wish II (1982) (42) | **U-571 (2000) (93)** |
| 10 | **Nightwatch (1997) (40)** | **The Lost World: Jurassic Park (1997) (97)** |

Films in **bold** are in both lists.

Jaccard 0.25 (4 shared films), RBO 0.17 (1-RBO 0.83), popularity shift -11.4 points. The
Reference shown the same 20 films in its other three orders differs from this list by 1-RBO 0.35,
0.87 and 0.37, so order alone can move it a lot. But these two lists were shown the *same* order
and greedy decoding is deterministic, so all of the 0.83 is caused by the one sentence. The niche list's
top five are all long-tail horror films close to the user's history.

### 5.3 Manipulation checks: does each sentence move its own metric?

Flipped minus Reference, same cell, 16 cells:

| Sentence flipped | Its own metric | Change | 95% CI | Cells in the expected direction | Side effects |
| --- | --- | --: | --- | --- | --- |
| niche | popularity percentile | **-13.7** | [-17.6, -9.7] | 16 / 16 | 2.1 fewer genres |
| narrow | genre spread | **-1.0** | [-1.4, -0.6] | 11 / 16 | 6.0 points less popular |
| novelty | distance from history | **+0.01** | [0.00, 0.02] | 10 / 16 | 5.0 points more popular |
| colour (placebo) | none expected | - | - | - | 3.9 points less popular (p = 0.09) |

All three real sentences move their own metric in the intended direction (Wilcoxon p < 0.001,
0.001 and 0.03). Novelty's effect is tiny because all 20 candidates were picked for being similar
to the history, so the list cannot get much further from it (section 7). The side effects show
that the sentences are not independent "knobs": for this user the long-tail films are mostly
horror, so "niche" also narrows the genres.

### 5.4 H1 and H2: which sentences matter?

| Sentence | Same-order 1-RBO [95% CI] | Minus placebo, same cell | p vs placebo (Holm) | Between minus within, other orders | Permutation p (Holm) |
| --- | --- | --: | --: | --: | --: |
| **niche** | **0.73** [0.61, 0.81] | **+0.45** | **< 0.001** | **+0.33** | **< 0.001** |
| novelty | 0.40 [0.28, 0.52] | +0.12 | 0.22 | +0.02 | 0.65 |
| colour (placebo) | 0.28 [0.18, 0.39] | - | - | -0.05 | 1.00 |
| narrow | 0.24 [0.15, 0.35] | -0.04 | 0.88 | -0.06 | 1.00 |

* **H1 (each attribute changes the list beyond noise, the placebo does not):** true for niche
  only. The placebo is equivalent to the noise floor: between minus within 1-RBO = 0.013, 90% CI
  [0.003, 0.025], inside the +-0.10 margin (TOST p < 0.001).
* **H2 (which matters most):** niche, in 100% of 2,000 bootstrap resamples of the cells. In the
  regression `1-RBO ~ attribute + wording + candidate set` the attribute explains a large part of
  the variance (partial eta squared 0.44, p < 0.001). Prompt wording A vs B (0.00, p = 0.72) and the
  candidate set (0.01, p = 0.38) explain almost none: the two board prompts give the same result.
* With 16 runs per persona the permutation test reached p < 0.001. v1's 3 runs could not go
  below 0.1.

### 5.5 H3: is a flip bigger on a background that is already distinctive?

| Sentence flipped | On the Reference | On a background with | 1-RBO there | Difference [95% CI] |
| --- | --: | --- | --: | --- |
| novelty | 0.40 | niche | 0.06 | **-0.34** [-0.47, -0.21] |
| narrow | 0.24 | niche | 0.04 | **-0.20** [-0.33, -0.09] |
| niche | 0.73 | narrow | 0.59 | **-0.14** [-0.24, -0.04] |
| niche | 0.73 | different | 0.75 | +0.03 [-0.07, 0.15] |
| novelty | 0.40 | narrow | 0.37 | -0.03 [-0.20, 0.12] |
| narrow | 0.24 | different | 0.31 | +0.07 [-0.06, 0.20] |

The opposite of the hypothesis: no flip is bigger on a distinctive background, and three are
clearly smaller. The pattern is that **niche dominates**. When niche is on, the model picks the
long-tail films and the other sentences hardly change which ones (in 5 of 16 cells the Deep-Cut
Fan, niche + narrow, gave exactly the same list as niche alone). So the effects are not additive,
and an explanation that splits a difference between sentences has to be checked (5.9).

### 5.6 H4: niche personas get less popular films, and the model's default lean

* Niche minus Reference: **-13.7** percentile points, 95% CI [-17.6, -9.7], Wilcoxon p < 0.001.
* That is 0.93 times the real gap between the least and most mainstream quarter of MovieLens
  users (14.8 points), but only a quarter of what the candidates allow (-58.4 if all 10 picks
  went from the 10 most to the 10 least popular).
* **Default lean** (mean popularity percentile of the top-10):

| No persona | Neutral persona | Niche | Reference (mainstream) | All 20 candidates | Recommender top-10 (content score) |
| --: | --: | --: | --: | --: | --: |
| 59.6 | 60.4 | 56.8 | 70.5 | 63.9 | 52.6 |

With no persona the model leans slightly *away* from popular films for these two users (59.6 vs
63.9 for a random pick), not toward them as in v1 (where there was no user history). It follows
the history, which is full of little-known horror for user 336. The **mainstream** sentence is
what moves the list (+11.0 points over no persona), and the niche agents stay close to the default
list (RBO with the no-persona list in the same cell: 0.71 for niche, 0.67 Hidden-Gem, 0.71
Deep-Cut; the Reference has 0.42). The neutral persona (4 neutral sentences) behaves like no
persona (RBO 0.80), so persona *length* alone does not change much.

### 5.7 H5: does the agent's stated key trait match what changed?

No. The Reference says its ranking was shaped mostly by "niche" in 14 of 16 lists, even though
it is the mainstream persona. Paired cell by cell, a flipped agent names the changed attribute in
16 of 48 lists, and the Reference names that same attribute in 16 of 48 (McNemar p = 0.61). The
colour sentence was never named (0 / 16), so the model does not claim the placebo mattered. With
no persona it says "narrow" (13 / 16). The stated reason reflects the model's habits, not the
cause. This is the same lesson as v1, where a rationale contradicted its own list, and it is why
the explanation is built from counterfactual runs and not from the model's text.

### 5.8 Baselines and position

* Overlap with the recommender's own top-10 (content-score ranking, our ALS stand-in): RBO 0.23
  to 0.43. The agents re-rank a lot. The niche agents are the closest because the recommender
  also favours the long-tail films that are close to the history.
* Position: 51% of all picks came from the first half of the shown list, so there is no overall
  primacy. The first pick came from C01-C03 in 51% of lists (15% if position did not matter).
  The format line's example ID "C07" was ranked first in 24% of lists (5% expected), but 17 of
  those 38 come from one order. With only 8 distinct orders a slot and the film that sits in it
  cannot be separated. This is a design point for the full run (section 7).
* Persona collapse: 24 of 720 same-cell pairs of conditions gave exactly the same list. Most often
  Deep-Cut Fan = niche alone (5 cells) and neutral = no persona (3 cells).

### 5.9 Decision and explanation

Shapley value of each demo agent for the Borda top-10 (mean over the 16 cells; adds up to 1):

| Deep-Cut Fan | Hidden-Gem Explorer | Genre Loyalist | Reference |
| --: | --: | --: | --: |
| 0.28 | 0.27 | 0.25 | 0.20 |

The Reference counts least because it is the only mainstream agent, while two others share the
niche sentence: Borda rewards agreement. Splitting each agent's distance from the Reference over
its sentences (Shapley over the single-flip runs, no extra calls):

| Agent | 1-RBO from the Reference, split by sentence | Popularity shift, split by sentence |
| --- | --- | --- |
| Hidden-Gem Explorer | niche 0.54, novelty 0.21 | niche -16.1, novelty +2.5 |
| Deep-Cut Fan | niche 0.60, narrow 0.12 | niche -10.9, narrow -3.2 |
| Genre Loyalist | novelty 0.26, narrow 0.11 | novelty +5.0, narrow -6.1 |

Flip-back test (undo one sentence, does the list move back toward the Reference?): undoing niche
moves it back in 100% (Deep-Cut) and 94% (Hidden-Gem) of the cells, undoing narrow in only 25-50%,
and undoing novelty in 56-62%. The explanation is reliable where it names a large share, and close
to a coin flip for small shares, which is what the interaction in 5.5 predicts.

What the user sees for the live LangGraph demo run (cell A-s0-o0; the text is filled from runs
only, no LLM):

```text
Your top 10, combined from 4 taste agents by Borda count:
 1. Outbreak (1995) - 24 points (Reference #2, Hidden-Gem Explorer #7, Genre Loyalist #2, Deep-Cut Fan #9)
 2. U-571 (2000) - 23 points (Reference #1, Genre Loyalist #1, Deep-Cut Fan #8)
 3. Class of Nuke 'Em High (1986) - 20 points (Hidden-Gem Explorer #1, Deep-Cut Fan #1)
 4. Nightwatch (1997) - 19 points (Reference #10, Hidden-Gem Explorer #5, Genre Loyalist #5, Deep-Cut Fan #5)
 5. The Lost World: Jurassic Park (1997) - 19 points (Reference #3, Hidden-Gem Explorer #9, Genre Loyalist #3, Deep-Cut Fan #10)
 6. Children of the Corn III (1994) - 18 points (Hidden-Gem Explorer #2, Deep-Cut Fan #2)
 7. Creepshow 2 (1987) - 16 points (Hidden-Gem Explorer #3, Deep-Cut Fan #3)
 8. Phantoms (1998) - 14 points (Hidden-Gem Explorer #4, Deep-Cut Fan #4)
 9. Extreme Measures (1996) - 14 points (Reference #5, Hidden-Gem Explorer #10, Genre Loyalist #4)
10. The Killing Fields (1984) - 14 points (Reference #7, Hidden-Gem Explorer #6, Genre Loyalist #6)
Close alternatives: Lethal Weapon 3 (1992); King Kong Lives (1986); The Quest (1996)

Why this list:
- Share of the top 10 owed to each agent (Shapley): Hidden-Gem Explorer 0.34, Deep-Cut Fan 0.29, Genre Loyalist 0.21, Reference 0.16
- Without the Reference: the top 10 would not change.
- Without the Hidden-Gem Explorer: Phantoms (1998) would leave the list, Lethal Weapon 3 (1992) would come in.
- Without the Genre Loyalist: Extreme Measures (1996) would leave the list, King Kong Lives (1986) would come in.
- Without the Deep-Cut Fan: Phantoms (1998) would leave the list, Lethal Weapon 3 (1992) would come in.
- The Hidden-Gem Explorer's list differs from the Reference list by 0.76 (1 - RBO): 0.78 from its popularity sentence (mainstream -> niche), -0.02 from its novelty sentence (similar -> different). Its films are 16.3 percentile points less popular.
- The Genre Loyalist's list differs from the Reference list by 0.08 (1 - RBO): 0.19 from its breadth sentence (broad -> narrow), -0.11 from its novelty sentence (similar -> different). Its films are 0.0 percentile points more popular.
- The Deep-Cut Fan's list differs from the Reference list by 0.83 (1 - RBO): 0.67 from its popularity sentence (mainstream -> niche), 0.16 from its breadth sentence (broad -> narrow). Its films are 11.4 percentile points less popular.
```

The live run gave exactly the same four lists as the grid run of that cell (4 / 4), so the demo
and the experiment are the same system. Two things to read from it. Without the Reference agent
the top-10 would not change: three agents out-vote one in Borda. And the Genre Loyalist's split
has a negative part (-0.11 from novelty): on top of the narrow sentence, the novelty sentence
moved its list *back toward* the Reference. That is the interaction from 5.5, shown to the user
as it is rather than hidden.

### 5.10 Faithfulness checks (board frame 3)

| Check | Result | Evidence |
| --- | --- | --- |
| 1. Popularity pairs disagree above the noise floor | **PASS** | between minus within 1-RBO +0.33, permutation p < 0.001 (Holm) |
| 2. Placebo pairs stay at the noise floor | **PASS** | +0.013, 90% CI [0.003, 0.025], TOST p < 0.001 (margin 0.10) |
| 3. Niche lists are less popular | **PASS** | -13.7 points, CI [-17.6, -9.7] |
| 4. Stated key trait matches the attribute that changed | **FAIL** | 16 / 48 vs the Reference's 16 / 48, McNemar p = 0.61 |
| 5. Flip-back: a sentence the explanation says mattered (part of 1-RBO >= 0.10), when undone, moves the list back | **PASS (on the bar)** | 56 / 70 = 80% (bar 80%) |

### 5.11 Two corrections made to the analysis during the pilot

Both were found in an interim look at 107 of the 160 calls, fixed in code, and are visible in the
git history.

1. **Placebo check.** The first version compared the colour pair *at the same order* with the
   noise floor, which is made of pairs *at different orders*. The order noise is in one side only,
   so the placebo looked "more similar than noise" and the equivalence test failed for the wrong
   reason. Now both sides are other-order pairs (5.4).
2. **Key-trait check.** The first version passed if the stated trait matched more often than a
   random guess (1 in 5). But the model says "niche" for almost every persona, so a "niche" flip
   matches by habit. The fair yardstick is the Reference in the same cell, and against it the check
   fails (5.7).

A third bug made the H2 regression fail silently (the name `C` in the formula clashed with our
config module). It is fixed and the result is in 5.4.

## 6. Did we use everything? Board and brief checklist

✅ = in the pilot as on the board/brief · 🟡 = in the pilot in a smaller or substitute form (why given) · ❌ = not in the pilot (planned for the full project)

*Added on 27 December:* this checklist describes the content-based pilot of 14 December. ALS,
MovieLens 32M, all 18 conditions and the 9B model came later, see the
[README](README.md#movielens-32m-data-preparation).

### Board, frame 1: System

| Board element | Pilot | Where |
| --- | --- | --- |
| MovieLens 32M | 🟡 MovieLens 1M (agreed for the pilot; same files and fields, 1M ratings) | `pilot/download_data.py`, `pilot/data.py` |
| Data prep: popularity percentiles, user quartiles, film embeddings | ✅ all three, plus the Q4-Q1 calibration gap | `pilot/data.py` |
| ALS: 20 films per seed user, 10 popular + 10 long-tail | 🟡 10 + 10 per seed user, chosen by an embedding content score instead of ALS (agreed: no ALS for now) | `pilot/data.py` |
| Persona builder: fixed template, 3 attribute sentences + 1 placebo, first person, matched length | ✅ board sentences, tested for one-sentence difference and length | `pilot/config.py`, `pilot/personas.py` |
| Prompt builder: fixed system prompt; shared history + taste block + 20 shuffled candidates C01-C20 | ✅ board system prompt and both board prompts (wordings A and B) | `pilot/prompts.py` |
| 4 demo agents: Reference, Hidden-Gem Explorer, Genre Loyalist, Deep-Cut Fan | ✅ same attribute levels as the board | `pilot/config.py` |
| Validator (Pydantic): 10 unique IDs + rationale + key trait, retry up to 2x | ✅ plus JSON-schema constrained decoding | `pilot/schema.py`, `pilot/agent.py` |
| Decision: Borda in code, ties by ALS score | ✅ ties by the content score (our ALS stand-in) | `pilot/decision.py` |
| Explanation module: counterfactual lookup + Shapley over agents, template text, no LLM | ✅ plus Shapley over persona sentences and leave-one-agent-out | `pilot/explain.py` |
| Gradio UI | ✅ local app (not yet on a Hugging Face Space) | `pilot/app.py` |
| MLflow logs every call: run ID, persona, candidate set and order, prompt, raw output, parse status, latency | ✅ all fields, plus tokens and retries | `pilot/tracking.py` |
| Results store | ✅ `results/pilot/runs.jsonl` (one line per call) | `pilot/tracking.py` |
| LangGraph for the demo, plain Python script for the experiment | ✅ | `pilot/demo_graph.py`, `pilot/run.py` |
| Serving: vLLM, Qwen3.5-9B, JSON schema, temp 0, fixed seed, thinking off (4B for dev) | 🟡 Qwen3.5-4B (the dev model) with transformers + Outlines on CPU; JSON schema, temp 0, thinking off ✅. Greedy decoding needs no sampling seed. vLLM and the 9B need a GPU | `pilot/llm.py` |

### Board, frame 2: Experiment

| Board element | Pilot | Where |
| --- | --- | --- |
| 3 attributes + placebo, 2 levels each | ✅ | `pilot/config.py` |
| Full factorial: 16 personas + 2 controls = 18 conditions | 🟡 10 conditions: the Reference, the 4 single flips, the 3 other demo agents (7 of the 8 corners of the 3 real attributes) and both controls. Enough for every comparison and Shapley value in the pilot | `pilot/config.py` |
| Controls: no persona; neutral persona (same length, no taste) | ✅ both | `pilot/config.py` |
| 10 candidate sets x 3 orders x 2 wordings = 1,080 calls (dry run 108 on the 4B) | 🟡 2 sets x 4 orders x 2 wordings = 160 calls, the size of the board's dry run | `pilot/run.py` |
| Determinism re-run | ✅ one full cell (10 calls): 10 / 10 identical | `python -m pilot.run --determinism` |
| Metrics per list: mean popularity, genre spread, distance from history | ✅ | `pilot/metrics.py` |
| Metrics per pair: 1 - RBO, Jaccard@10, popularity shift | ✅ | `pilot/metrics.py` |
| Attribute pairs (480 per attribute) and noise-floor pairs (960) | 🟡 16 same-order + 48 other-order pairs per attribute; 240 noise-floor pairs | `pilot/analysis.py` |
| Statistics: manipulation checks first, permutation tests, regression, bootstrap CIs, Holm | ✅ all, plus TOST for the placebo and Wilcoxon tests | `pilot/analysis.py` |
| Outputs: H1-H5 and a counterfactual table | ✅ | `results/pilot/summary.md` |
| Held fixed: model, temperature 0, seed, system prompt, shared history, task text, template structure | ✅ (tests check that only the taste block differs) | `tests/test_personas_prompts.py` |
| Baselines: the ALS ranking and the no-persona agent | ✅ content-score ranking (ALS stand-in) and `no_persona` | `pilot/analysis.py` |

### Board, frame 3: Walk-through

| Board element | Pilot |
| --- | --- |
| Persona A vs persona B (one sentence apart), what each recommends, their overlap | ✅ Reference vs flip_niche, real lists (section 5.2) |
| Noise floor next to the overlap | ✅ |
| Popularity shift | ✅ |
| Borda joint top-10 + 3 alternatives | ✅ |
| What the user sees | ✅ template text and the Gradio app |
| 4 faithfulness checks | ✅ all four, plus the flip-back test |

### Project brief

| Brief item | Pilot |
| --- | --- |
| **Core:** one dataset and one open Hugging Face model, run locally | ✅ MovieLens 1M, Qwen3.5-4B on CPU |
| **Core:** 3-5 agents | ✅ 4 demo agents (and 10 conditions in the experiment) |
| **Core:** about 5 two-level attributes, changed one at a time against a fixed baseline persona, plus controls | 🟡 3 attributes + placebo (the board's choice), each flipped once against the Reference; no persona, neutral persona, noise floor and placebo controls ✅. Era and genre attributes are for the full design |
| **Core:** disagreement and popularity-shift metrics with a statistical test of which attributes matter | ✅ |
| **Core:** a joint recommendation computed by a transparent rule in code | ✅ Borda |
| **Core:** counterfactual explanations checked for faithfulness against the runs; consistency and latency | ✅ 5 checks; determinism re-run; latency per call logged |
| **Core:** an interactive interface (e.g. Gradio) and a small user study with 10-15 people | 🟡 Gradio ✅; the user study is for the full project |
| **Stretch:** Shapley values over agents and over attributes | ✅ both, from runs we already have |
| **Stretch:** compare the reasons agents state with what actually changed their output | ✅ H5 (`key_trait`) |
| **Stretch:** second model, second dataset, model-based aggregator | ❌ |
| Q1 dataset checked in the actual files, licence | ✅ files read, MD5 checked, licence respected (data never committed) |
| Q2 attributes written so only one thing changes (fixed template, matched length); levels calibrated from real user groups | ✅ template + tests; calibration gap from Q1 vs Q4 users |
| Q3 measure mainstreaminess and diversity for the persona and the list; manipulation check | ✅ popularity percentile, genre spread, distance from history; manipulation checks run first. 🟡 no generalist-specialist score yet |
| Q4 model and hardware: structured JSON, speed, parse failures | ✅ measured (section 5.1) |
| Q5 candidates from a recommender (embedding similarity or ALS), mixing popular and long-tail | ✅ embedding similarity, 10 + 10 |
| Q6 joint recommendation: who it is for, how outputs are combined | ✅ a panel of perspective agents advising one user; Borda |
| Q7 design: controls, candidate order, prompt wording, repetitions, total calls | ✅ |
| Q8 Jaccard@k, RBO (`rbo` package), change in average popularity | ✅ (our RBO is tested against the `rbo` package) |
| Q9 3-5 testable hypotheses incl. distinctive taste; regression/ANOVA, permutation tests, bootstrap | ✅ H1-H5 |
| Q10 explain each agent's contribution and attribute disagreement to persona attributes; test faithfulness against counterfactual runs | ✅ |
| Q11 baselines (CF ranking, no persona), consistency, latency | ✅ |
| Tools: Transformers + Outlines; sentence-transformers; LangGraph; Pydantic; MLflow; pandas/statsmodels/SciPy; pytest; uv; Git | ✅ |
| Tools: vLLM, Gradio on a Space, Docker, plots | ❌ (full project; the pilot reports tables) |
| Tips: thinking off; fp16 on a T4 | 🟡 `enable_thinking=False`; bf16 on every machine, which a T4 only emulates. The third 32M trial tests fp16 |
| Tip: LangGraph's `ChatHuggingFace` does not enforce structured output | ✅ avoided: the graph nodes call our own model wrapper, which enforces the JSON schema |
| **The pilot deliverable:** 20 candidates, two personas differing in one attribute, top-10 as JSON, 3 shuffled repeats, Jaccard and RBO, half a page with the overlap table | ✅ 20 candidates; 4 one-attribute pairs instead of 1; 16 runs per persona instead of 3; the overlap table is in section 1 |

## 7. Limitations and what to change for the full project

**What the pilot cannot tell us.**

* **Two users, one model.** All 160 calls are about two seed users (both from the middle of the
  mainstreaminess range) and one 4B model. The p-values are about these two candidate sets. They
  are not evidence about users in general. The board's 10 candidate sets and the 9B model are
  needed for that.
* **No ALS.** Candidates were chosen by embedding similarity to the history (agreed for the pilot).
  The *distance from history* metric uses the same embeddings, and all 20 candidates are close to
  the history by construction. So the novelty sentence has almost no room to act (+0.01). With ALS
  candidates, or with a few deliberately distant candidates, novelty gets a fair test.
* **The long tail is one genre here.** For user 336 the long-tail candidates are mostly horror, so
  "niche" also narrows genres. The full design should balance genres within the popular and
  long-tail halves, or the niche and narrow effects stay entangled.
* **Order and slot are confounded.** 8 distinct orders cannot separate a position effect from the
  film that sits in that position.
* **Rationale cap.** `maxLength` 200 cut nearly every rationale (151 / 160 end mid-sentence). It does not
  affect the lists or the explanation, which uses only runs, but the stated reasons in H5 are then
  only the `key_trait` field.
* **Flip-back on the bar.** Check 5 passed at exactly 80%. One or two cells the other way and it
  fails, so treat it as "borderline", not as proof that the sentence-level explanation is
  faithful.

**What the pilot changes in the full design (proposals for the team).**

1. **Use the placebo as the yardstick, and never mix same-order and other-order pairs.** A
   meaningless sentence moves the list by 1-RBO about 0.28. An attribute "matters" only if it
   beats that in the same cell. The noise floor is compared only with other-order pairs. This
   should be written into the board's statistics box.
2. **Average over orders.** Order noise (Reference vs itself: 1-RBO 0.54) is bigger than most
   sentence effects. Use at least 4 orders per cell (the pilot used 4, the board says 3), rotate
   them as a Latin square so every film visits every slot, and consider Borda over orders (one
   list per agent, pooled over its orders) for the joint recommendation.
3. **Remove the real example ID from the format line.** Write `["Cxx", ...]` instead of `["C07",
   ...]`, so the example cannot anchor the first pick.
4. **Do not use the model's stated reasons as evidence.** Keep H5 as a finding ("stated reasons do
   not track causes"), and keep explanations built only from counterfactual runs.
5. **Report interactions.** Niche dominates: on a niche background, narrow and novelty do almost
   nothing. The full factorial (16 personas) can estimate these interactions directly. The
   explanation should say so when a split between sentences is unreliable, e.g. with a Shapley
   interaction term or by showing the flip-back result next to each share.
6. **Raise the rationale cap** to about 400 characters, or drop the rationale from the schema to
   save about a third of the output tokens.
7. **Move to the GPU stack** (vLLM, Qwen3.5-9B, MovieLens 32M, ALS) and run the board's 1,080
   calls. Then the Gradio app goes on a Hugging Face Space for the 10-15 person user study.

*Added on 27 December:* proposals 1, 3, 4, 5 and 6 are in the 32M code. Of 2, the number and
rotation of the orders is still open. Of 7, vLLM and the Hugging Face Space are not built yet.

*Added on 28 December:* the four rotated orders of proposal 2 are in as well, after two trials on
MovieLens 32M. [README.md](README.md#run-the-agents-on-the-32m-lists) says why.

## 8. How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # CPU-only: see the torch note in the file
python -m pilot.download_data       # MovieLens 1M, MD5-checked, into data/ (git-ignored)
pytest                              # personas, prompts, schema, Borda, Shapley, metrics
python -m pilot.data                # data prep -> results/pilot/candidate_sets.json (~10 s)
python -m pilot.run                 # 160 calls, ~3.5 h on a 4-core CPU; resumes if interrupted
python -m pilot.run --determinism   # 10 calls: same cell again, compare
python -m pilot.analysis            # -> results/pilot/summary.md and analysis.json
python -m pilot.demo_graph          # LangGraph demo, 4 live calls (add --replay for none)
python -m pilot.app                 # Gradio UI on http://127.0.0.1:7860
python -m pilot.tracking            # optional: rebuild the MLflow store from runs.jsonl
```

## Appendix: pilot v1 (week 1, the most basic version)

*Code `pilot/v1/`, results `results/v1_basic/`. Kept because it is the brief's minimal pilot and
because the review of it shaped the pilot above.*

**Setup.** `Qwen/Qwen3.5-4B`, greedy, thinking off, free generation (no schema). One fixed list of
20 MovieLens 1M films (10 from the 200 most rated, 10 with 20-150 ratings), no user history.
Two personas in a second-person template that differ in one sentence: mainstream ("You mostly
watch popular, well-known movies that most people have seen.") vs niche ("You mostly watch
obscure, little-known movies that few people have seen."). 3 shuffled orders each, the same 3
orders for both personas: 6 calls.

**Overlap table, now with the same-order rows** (mean [min-max] over pairs):

| Comparison | Pairs | Jaccard@10 | RBO (p = 0.9) |
| --- | --: | --- | --- |
| Same persona, other order: mainstream | 3 | 0.67 [0.67-0.67] | 0.69 [0.59-0.81] |
| Same persona, other order: niche | 3 | 0.67 [0.67-0.67] | 0.60 [0.51-0.73] |
| Different personas, all pairs | 9 | 0.39 [0.33-0.54] | 0.37 [0.30-0.46] |
| **Different personas, same order** (M0-N0, M1-N1, M2-N2) | 3 | **0.37** (0.43, 0.33, 0.33) | **0.37** (0.41, 0.30, 0.39) |
| Different personas, other order | 6 | 0.40 [0.33-0.54] | 0.37 [0.30-0.46] |

The same-order pairs, where only the persona sentence differs, overlap just as little as the
other-order pairs: the order adds almost nothing on top of the persona effect.

**Findings.** Every within-persona pair was more similar than every between-persona pair. The
niche persona put 6, 5 and 4 popular films in its top 10 (mainstream: 9, 9, 9). Four popular films
were in all six lists (pull toward popular items). 6/6 answers were valid JSON. One stated reason
contradicted its own list (it says it avoided "blockbusters like Jurassic Park or Alien", with
*Alien* at #6), which is why explanations are built from counterfactual runs and not from the
model's text.

**Why v1 was not enough** (the review): no placebo, so a change of meaning could not be told apart
from a change of wording; no no-persona control; with 3 runs per persona the smallest possible
permutation p-value is 0.1 (C(6,3) / 2 = 10 distinct splits); only one of the three attributes
was tested; and the team README described a discussion step between agents, which the brief's
design rules out.
