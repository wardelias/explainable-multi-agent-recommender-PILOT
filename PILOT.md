# Pilot: does a one-attribute persona change move an LLM agent's top-10 more than noise does?

*Run on 14 Dec 2026. Code: `pilot/`. Raw outputs: `results/pilot/runs.jsonl`. Full tables:
`results/pilot/summary.md`.*

## Summary (half page)

**Question.** If two agents differ in one persona attribute, do their top-10 lists differ
more than two runs of the same agent when only the candidate order is shuffled?

**Setup.** `Qwen/Qwen3.5-4B` (bf16, greedy decoding, thinking off) run locally with
`transformers` on a 4-core CPU. MovieLens 1M. A fixed list of 20 candidate movies: 10 popular
(top 200 by number of ratings) and 10 less-known (20-150 ratings). Two personas that differ in
one sentence: **mainstream** ("You mostly watch popular, well-known movies that most people have
seen.") vs **niche** ("You mostly watch obscure, little-known movies that few people have
seen."). Each persona was asked for its top 10 as JSON, 3 times, with the candidates shuffled
(the same 3 orders for both personas). 6 model calls in total.

**Overlap table** (mean [min-max] over pairs; 1 = identical lists, 0 = nothing shared):

| Comparison | Pairs | Jaccard@10 | RBO (p = 0.9) |
| --- | --: | --- | --- |
| Same persona, shuffled: mainstream | 3 | 0.67 [0.67-0.67] | 0.69 [0.59-0.81] |
| Same persona, shuffled: niche | 3 | 0.67 [0.67-0.67] | 0.60 [0.51-0.73] |
| **Different personas** | 9 | **0.39 [0.33-0.54]** | **0.37 [0.30-0.46]** |

**Answer: yes.** Every between-persona pair is less similar than every within-persona pair, on
both metrics. Same-persona runs share 8 of 10 movies; different personas share 5-7.

**Manipulation check: the niche persona works, but only partly.** The mainstream persona put
9 popular movies in its top 10 in every run. The niche persona put 6, 5 and 4 (mean 5), and its
top 5 held 2 popular movies on average against 5 for mainstream. Four popular movies (*Alien*,
*Gattaca*, *Edward Scissorhands*, *This Is Spinal Tap*) were picked in all 6 runs: a sign of the
pull back toward popular items that the brief warns about.

**Practical findings.** 6/6 answers were valid JSON with 10 distinct ids from the list, without
constrained decoding or retries. About 42 s per call on CPU (~560 prompt tokens, ~105 output
tokens). The noise floor is not small: shuffling alone swaps 2 of the 10 movies. The model's
stated reasons are generic and once contradict the list (see "What we learned").

**Caveat.** One candidate list, one model, 3 repetitions: this shows the idea works. It is not
yet a statistical result.

---

## The pilot in depth

### 1. Why this pilot

The whole project rests on one assumption: that changing a persona attribute changes what an
agent recommends *by more than the model's own randomness*. If it does not, there is nothing to
explain. Persona effects in LLMs are often small (Hu & Collier 2024) and LLM rankers are
sensitive to the order of the candidates (Hou et al.), so we need to measure a **noise floor**
first: how much the list changes when nothing meaningful changes. The pilot compares two numbers:

- **within-persona overlap:** same persona, same candidates, only the order shuffled (noise)
- **between-persona overlap:** two personas differing in one attribute (signal + noise)

If between-persona overlap is clearly lower than within-persona overlap, the persona has a real
effect.

### 2. Data: MovieLens 1M (`pilot/data.py`)

- Downloaded from GroupLens and checked against the official MD5
  (`python -m pilot.download_data`). The licence allows research use but not redistribution, so
  `data/` is git-ignored and each of us downloads it.
- `movies.dat` gives id, title with year, and genres; `ratings.dat` gives 1,000,209 ratings.
- **Popularity of a movie = its number of ratings.** It is very skewed: the most-rated movie has
  3,428 ratings, the 200th has 1,011, and half of the 3,706 movies have fewer than about 120.
- Titles are made readable: MovieLens writes "Matrix, The (1999)"; the prompt says
  "The Matrix (1999)", which the model is more likely to recognise.

### 3. The 20 candidates

No recommender model in the pilot (decided to keep it as simple as possible). With a fixed seed
(42) we draw **10 popular movies** from the 200 most-rated and **10 less-known movies** from
those with 20-150 ratings. Without this mix the niche persona would have nothing niche to choose.
The popular ones range from rank 16 to 175; the less-known ones from rank 1,734 to 2,997.

| Popular (rank) | Less-known (rank) |
| --- | --- |
| Shakespeare in Love (16), Alien (31), 2001: A Space Odyssey (46), Edward Scissorhands (70), A Christmas Story (96), The Lost World: Jurassic Park (116), Rushmore (129), This Is Spinal Tap (159), The Thomas Crown Affair (171), Gattaca (175) | A Raisin in the Sun (1,734), Excess Baggage (2,113), High School High (2,197), Puppet Master 5 (2,448), Twilight 1998 (2,463), Steal This Movie! (2,670), Ed (2,785), Never Talk to Strangers (2,849), La Cérémonie (2,935), The Lodger 1926 (2,997) |

### 4. The two personas (`pilot/personas.py`)

Both personas use the same fixed template; only the last sentence changes:

> You are a movie fan. You enjoy many different genres. **You mostly watch popular, well-known
> movies that most people have seen.** *(mainstream)*
>
> You are a movie fan. You enjoy many different genres. **You mostly watch obscure, little-known
> movies that few people have seen.** *(niche)*

The two sentences have the same structure and the same number of words (11), so the only thing
that changes is the meaning of that attribute. "Many different genres" keeps genre taste neutral.
The tests check that exactly one sentence differs.

### 5. The prompt and the answer format

Each call has a short system message ("You are a movie recommendation agent... You always answer
with a single JSON object") and a user message with the persona, the 20 candidates as
`id | title (year) | genres` in the shuffled order, and the instruction to pick the 10 that best
match the profile, best first, as:

```json
{"top10": [10 movie ids from the list above], "reason": "<one sentence explaining your choice>"}
```

We use the MovieLens id rather than the position number so that an id means the same movie in
every shuffle. `pilot/parsing.py` accepts an answer only if it is valid JSON, follows the schema
(a Pydantic model), and has exactly 10 distinct ids that are all in the candidate list.

### 6. Model and decoding (`pilot/llm.py`)

- `Qwen/Qwen3.5-4B` from Hugging Face (Apache-2.0), the brief's development model.
- Plain `transformers`, bf16 on CPU (this machine had no GPU). On a T4 it uses fp16.
- **Thinking turned off** (`enable_thinking=False`), as the brief advises.
- **Greedy decoding** (`do_sample=False`): the same prompt always gives the same answer. So the
  only thing that differs between the 3 runs of a persona is the candidate order. This makes the
  within-persona comparison a clean measure of order sensitivity.

### 7. Repetitions

3 repetitions. Repetition *r* shuffles the candidates with seed 42 + *r*, and **both personas
see the same 3 orders**, so the persona is the only difference within a repetition.
2 personas x 3 orders = **6 calls**, about 4.5 minutes in total.

### 8. Metrics (`pilot/metrics.py`)

- **Jaccard@10** = shared movies / distinct movies across both lists. It ignores order. With
  two lists of 10: 8 shared = 0.67, 7 shared = 0.54, 6 = 0.43, 5 = 0.33.
- **Rank-Biased Overlap (RBO, p = 0.9)** compares the lists at depth 1, 2, ..., 10 and gives the
  top ranks more weight (with p = 0.9 the first 10 ranks carry about 86% of the weight). Two
  lists with the same movies in a different order get Jaccard 1 but RBO below 1. We implemented
  the extrapolated version (Webber et al. 2010) ourselves; a test checks it against the `rbo`
  package on 50 random pairs.
- Pairs: 3 within mainstream, 3 within niche, 9 between (every mainstream run vs every niche run).

### 9. Results

The full output, with all 15 pairs and the six lists side by side, is in
`results/pilot/summary.md`. The main points:

1. **The persona effect is larger than the noise.** Mean RBO 0.64 within persona vs 0.37
   between; mean Jaccard 0.67 vs 0.39. The ranges do not overlap: the least similar
   within-persona pair (RBO 0.51) is still more similar than the most similar between-persona
   pair (0.46).
2. **The noise floor is real.** Shuffling alone changes 2 of 10 movies in every repeated run
   (Jaccard exactly 0.67 each time). About 7-8 movies form a stable core per persona and the last
   2-3 slots swap depending on the order. It is not a simple "pick the first items" bias: 31 of
   the 60 picks came from the first half of the shuffled list, where 30 would be no bias.
3. **The niche persona moves toward less-known movies, but not all the way.**

   | Persona | Popular movies in top 10 (per run) | Popular in top 5 (mean) | Median ratings of picks (mean) |
   | --- | --- | --: | --: |
   | mainstream | 9, 9, 9 | 5.0 | 1,282 |
   | niche | 6, 5, 4 | 2.0 | 578 |

   The niche persona puts less-known films first (*Steal This Movie!* or *The Lodger* at #1 in
   every run), but it still keeps famous films like *Alien* and *Gattaca*, which it seems to
   treat as "cult" or "critically acclaimed". Four popular movies appear in all six lists.
4. **JSON was reliable and calls were slow.** 6/6 valid answers on the first try without
   constrained decoding. 38-47 s per call on CPU, about 105 output tokens per answer.

### 10. What we learned for the main study

- **The idea works,** so the controlled one-attribute-at-a-time design is worth building.
- **Always report the noise floor.** Order alone moves 20% of the list, so every persona effect
  must be compared with same-persona shuffled runs, as planned on the board.
- **The pull toward popular items is visible already** (4 popular movies in every list). This
  supports measuring popularity shift as its own outcome and keeping the 10-popular /
  10-less-known balance (or the board's 7 head / 7 mid / 6 tail) in every candidate set.
- **Stated reasons are not faithful explanations.** All reasons are generic ("widely recognized
  classics... span multiple genres"). In niche run 1 the model says it chose its films *instead of*
  "blockbusters like Jurassic Park or Alien", yet *Alien* is #6 on that list. This is exactly why
  the explanation must come from the counterfactual runs, not from the model's own text.
- **CPU is fine for a pilot, not for the study.** The board's main design has 6,400 calls; at
  ~42 s per call that is about 75 hours on this CPU. The main runs need a GPU with vLLM batching
  (and JSON-schema decoding as a safety net, even though free generation worked here).

### 11. Limitations

One candidate list, one model, one wording of the attribute, greedy decoding, 3 repetitions.
The 15 pairs share runs, so they are not independent and we report no p-value. The candidates
were sampled by popularity, not by a recommender for a real user. All of this is by design for
a one-day pilot.

### 12. Next steps (smallest first)

1. Same pilot with more candidate sets (for example 10 seeds) and 5 orders, to get a first
   permutation test of within vs between overlap.
2. Add the controls: no persona, and the placebo attribute (favourite colour), which should
   look like the noise floor.
3. Flip the other attributes one at a time against the baseline persona.
4. Move to vLLM on a T4 (fp16) and measure seconds per call there.
5. Switch the candidates to the ALS generator described on the board.

### How to reproduce

```bash
pip install -r requirements.txt
python -m pilot.download_data
pytest
python -m pilot.run        # ~5 min on a 4-core CPU, faster on a GPU
python -m pilot.analyze
```
