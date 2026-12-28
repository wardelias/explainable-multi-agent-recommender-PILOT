# Pilot review and run guide

**Recommendation.** Keep the content experiment as V1. Run the original prompt and orders on ALS for V2. Treat the two modified grids as a study of the combined prompt and ordering change. Compare matched order-zero runs to investigate the format instruction separately.

This review uses the saved MovieLens 1M pilot with Qwen/Qwen3.5-4B, seed users 336 and 2140, ten conditions, four orders and two wordings. The four grid names below are local to this comparison. The older week-one code in `pilot/v1/` is a separate experiment.

## What the 160 saved rankings support

Changing the popularity sentence to prefer less familiar movies lowered the mean popularity percentile by **13.68 points**. The change went in that direction in all 16 matched comparisons. Niche also had the largest extra disagreement above order noise. Novelty is worth testing again. Its comparison with the colour placebo gave Holm-adjusted p = 0.219208, and its joint-wording result was sensitive to the choice of permutation unit.

| Attribute | Extra disagreement | Separate raw p | Separate Holm p | Joint raw p | Joint Holm p | vs colour, Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Niche | 0.33889 | 0.000244 | 0.000977 | 0.015625 | 0.062500 | 0.000137 |
| Novelty | 0.06135 | 0.001465 | 0.004395 | 0.015625 | 0.062500 | 0.219208 |
| Narrow | 0.01472 | 0.115479 | 0.115479 | 0.109375 | 0.156250 | 0.875519 |
| Colour | 0.01332 | 0.027344 | 0.054688 | 0.078125 | 0.156250 | — |

The joint check puts both Niche and Novelty above the 5% threshold after adjustment. The 16 comparisons reuse only two users. These are exploratory results for these histories, candidates and prompts. No claim about general user preferences or improved recommendation accuracy follows from this test. The historical report and saved summaries describe the previous analysis. Use this table for the revised H1 results.

### What was permuted

For every pair of different orders, compare the two cross-persona distances with the two same-persona distances. Each distance is 1 minus rank-biased overlap (RBO). The effect is the average cross-persona distance minus the average same-persona distance. A positive value indicates additional disagreement after the persona change. Each eligible block has equal weight.

- **Separate wordings.** Each user, order and wording gets one binary decision to swap the two persona labels. There are 16 such decisions and 65,536 assignments. Reversing all labels in any one of the four user-by-wording blocks preserves its distances. This explains the 4,096 symmetry classes. Niche had 16 extreme assignments and Novelty had 96.
- **Joint wordings.** Both wordings share the swap for each user and order. Two users times four orders give eight decisions and 256 assignments. Reversing all labels for either user preserves the statistic. Four assignments tied the maximum for Niche and for Novelty. Each raw p is 4/256 = 0.015625. Holm adjustment over four traits gives 0.0625 for both. Ten distinct users at four orders would give 2^40 assignments under this rule.
- **Placebo.** The last column uses a different question. At the same candidate order, how much larger is each trait's disagreement than colour's? The one-sided paired sign-flip test has a separate family of three comparisons.
- **Limits.** Exact counts describe a chosen swap rule. Its interpretation requires exchangeability under the null. Similar prompt wordings, repeated users and shared cyclic orders may induce dependence. Treat both swap schemes as sensitivity checks. For a main study, define a user-level outcome and uncertainty procedure before collecting more independent users.

### What happened at C07

The original format line contained an example starting with C07. That slot ranked first **38/160** times. C03 ranked first **42/160** times. The first ten input positions supplied **160/160** first picks, yet just **811/1,600** selections across the full output lists. Track first picks separately from top-ten membership.

For user 336, *Sleepy Hollow (1999)* occupied C07 in orders 1 and 2. It ranked first in 0/20 calls in order 1 and 17/20 in order 2. The example and the film in that slot stayed fixed. This is a reason to examine the surrounding order, even after removing the example.

*Added on 28 December:* removing the example did not solve it. In the first trial on MovieLens 32M the format line has no example, and first place still always went to one of the first ten films. C10 is a clue. It is among the first ten, but it was never first in the 320 answers of V1 and V2, while C08 and C09 were first 28 times. That points at the digits of the ID. [README.md](README.md#run-the-agents-on-the-32m-lists) describes the second trial that tests this.

## Four grids

The V2 grid was run after this review was written. Its counts below about pending records predate that run.

| Grid | Candidates and tie-breaker | Protocol | Run folder | Saved agent runs |
| --- | --- | --- | --- | ---: |
| V1 | Content | original | `results/pilot/` | 160 |
| V2 | ALS | original | `results/pilot_als/` | 160 |
| V3 | Content | balanced | `results/pilot_balanced/` | 0 |
| V4 | ALS | balanced | `results/pilot_als_balanced/` | 0 |

V1 versus V2 compares recommender pipelines under the old prompt. V3 versus V4 repeats that comparison under the revised protocol. The recommender affects candidate selection and the Borda tie-breaker. No held-out accuracy comparison has been run. Each recommender reuses its own frozen candidate file for all protocols.

The original protocol keeps `random_v1` and `v1_example`. The balanced protocol uses `cyclic_v2` and `v2_no_example`. Left shifts of 0, 5, 10 and 15 place each movie once in each five-slot group. Twenty rotations would cover all slots and still preserve cyclic neighbours. Use a design that varies neighbours too if adjacency is part of the research question.

**Budget.** The four grids have 640 planned records, including the existing 160. The 480 pending records exclude retries, optional determinism checks, live demos and optional extra diagnostics. The ALS candidate file contains no model rankings.

## Reproduce and run

Use the environment in [README.md](README.md#run-als). The following checks use saved rankings or test doubles. The analysis command regenerates the derived V1 summary and JSON in its own folder. The raw log stays unchanged.

```bash
python -m pytest -q tests/test_protocols.py tests/test_matched.py
python -m pilot.analysis --recommender content --protocol original
```

These commands start real inference. Use the same Qwen model, runtime and decoding settings where feasible. Add `--limit 10` to a run command to start with one cell. Running it again without the limit resumes outstanding records.

```bash
python -m pilot.run --recommender als --protocol original
python -m pilot.analysis --recommender als --protocol original
python -m pilot.run --recommender content --protocol balanced
python -m pilot.analysis --recommender content --protocol balanced
python -m pilot.run --recommender als --protocol balanced
python -m pilot.analysis --recommender als --protocol balanced
```

### Check the format line without new calls

Order zero is identical across protocols. Compare the 40 matching exposures for V1 versus V3, then V2 versus V4. The saved V1 baseline for this subset is **7/40** first picks at C07. The 40 pairs share just two distinct user-order combinations.

```bash
python -m pilot.compare_format --recommender content
python -m pilot.compare_format --recommender als
```

The comparison checks the logged model ID, constrained decoding flag, movie order, user, condition, wording and user prompt preceding the format line. The historical log cannot verify every runtime detail. The comparison tracks the whole format-line rewrite. To target the literal example ID, change only that ID in a separate, prespecified test.

An optional `--protocol format-only` run keeps all original orders with the revised format line. It costs another 160 planned calls per recommender. Add `--reference-only` for a 16-call smoke test. The V1 Reference condition picked C07 first only once out of 16. Use `--against format-only` with the comparison command to report coverage and matched results. These optional runs are outside the four-grid budget.

## Review checklist

- **Run compatibility.** The original protocol remains the default. Legacy records reproduce all 160 user prompts and orders. New runs store protocol, prompt version, order strategy, order seed, order count and candidate digest. Rebuilt prompts and orders must match before resume. Run, analysis, tracking, graph replay and the UI accept the same protocol options.
- **Incomplete records.** Count missing orders from the planned grid. Require both labels at each order and at least two complete orders per block. The joint check uses the intersection across wordings. Counts under `h1.matched_tests` distinguish incomplete orders, isolated orders and skipped blocks. No unsupported fallback is used. An unavailable estimate becomes JSON null.
- **Scale.** Python integers keep 16^20 exact. Choose exact versus Monte Carlo before enumerating swaps. Larger grids use bounded batches, a fixed seed and the plus-one correction. The two-value `label_permutation_test` interface remains available.
- **Test scope.** The saved content grid supplied the numerical regression tests. Simulated responses exercised the other three grids, including partial analysis, resume, replay, UI and tracking. Simulated responses are excluded from this package. Local MovieLens files and model caches are also excluded.
