# Trial 3 on MovieLens 32M

1 user, 144 of 144 calls to Qwen/Qwen3.5-9B, 144 valid answers, 0 needed a retry. Median 30.8 s per call, 95% under 31.4 s (2 x Tesla T4). 51 rationales reached the limit of 400 characters.
Repeating 18 calls gave the identical list 18 times.

With fp16 numbers instead of bf16, the same 18 questions took a median of 27.3 s instead of 31.3 s. 18 answers were valid, 10 lists were identical, and 9.6 of 10 films stayed on average.

**One user only, so there are no tests or intervals.**

## 1. Does each sentence do what it says?

Read this first. If a sentence fails here, the model did not follow it, and its results below say nothing about that taste. The change is measured when only this sentence is flipped. The p-value is one-sided, in the expected direction.

| Sentence | Measure | Expected | Change | 95% interval | Users as expected | p |
|---|---|---|---:|---:|---:|---:|
| Popularity | popularity percentile | down | -0.1 | – | 1 of 1 | – |
| Genres | distinct genres | down | -0.06 | – | 1 of 1 | – |
| New things | distance from history | up | 0.001 | – | 1 of 1 | – |

## 2. Which sentences change the list? (H1, H2)

**Against order noise.** Extra distance: 1 - RBO between two personas that differ in one sentence, minus 1 - RBO of one persona with itself, both at different film orders. The order noise itself is 0.25 (192 pairs, 192 planned). The last two columns repeat the test with 1 - Jaccard, which asks only which ten films are chosen. A film's place in the prompt affects its rank (section 10), so a result that holds both ways is safer.

| Sentence | Extra distance | 95% interval | p (Holm) | With 1 - Jaccard | p (Holm) |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.019 | – | – | 0.026 | – |
| Genres | 0.002 | – | – | 0.002 | – |
| New things | 0.002 | – | – | 0.008 | – |
| Favourite colour (placebo) | 0.001 | – | – | 0.002 | – |

The placebo counts as no effect if it stays within ±0.10. Equivalence test p: – (below 0.05 means equivalent).

**Against the placebo.** Distance at the same film order, minus the distance that changing the favourite colour causes (0.039).

| Sentence | Distance | Above the placebo | 95% interval | p (Holm) | Matters? |
|---|---:|---:|---:|---:|---|
| Popularity | 0.148 | 0.108 | – | – | not tested |
| Genres | 0.083 | 0.044 | – | – | not tested |
| New things | 0.067 | 0.027 | – | – | not tested |

Matters: "yes" means that the sentence beats both the order noise and the placebo. "Not followed" means that it failed the check in section 1, so nothing can be said about this taste.

**Under each prompt wording.** Extra distance with wording A: Popularity 0.016, Genres 0.003, New things 0.002, Favourite colour 0.001; B: Popularity 0.022, Genres 0.002, New things 0.002, Favourite colour 0.001. One persona asked in the other wording, at the same film order, moves its list by 0.14.

## 3. Does one taste change the effect of another? (H3)

Extra distance (as in section 2) of the flipped sentence, on personas whose other sentence is ordinary or distinctive (little-known films, few genres, unlike the usual). p-values are two-sided.

| Flipped | Other sentence | Other ordinary | Other distinctive | Difference | 95% interval | p (Holm) |
|---|---|---:|---:|---:|---:|---:|
| Popularity | Genres | 0.025 | 0.013 | -0.012 | – | – |
| Popularity | New things | 0.017 | 0.021 | 0.004 | – | – |
| Genres | Popularity | 0.000 | 0.004 | 0.004 | – | – |
| Genres | New things | 0.002 | 0.003 | 0.000 | – | – |
| New things | Popularity | 0.002 | 0.003 | 0.001 | – | – |
| New things | Genres | 0.003 | 0.002 | -0.001 | – | – |

Does distinctive taste spread agents apart? Positive: agents that share this taste are further apart than agents that share the ordinary one (left), or further from the list with no persona (right). One-sided p-values, not corrected for the four comparisons.

| Taste | Between agents | 95% interval | p | From no persona | 95% interval | p |
|---|---:|---:|---:|---:|---:|---:|
| little-known films | 0.006 | – | – | 0.045 | – | – |
| few genres | -0.024 | – | – | -0.023 | – | – |

## 4. How popular are the chosen films? (H4)

Mean popularity percentile of the ten films (100 = most rated).

- well-known personas: 75.7
- little-known personas: 75.6
- no persona: 74.2
- neutral persona: 74.6
- all 20 candidates: 70.8
- recommender's own top 10: 97.6

Flipping the popularity sentence moves a list by -0.1 points. Between the least and the most mainstream quarter of real MovieLens users the gap is 10.9 points.

## 5. Do agents name the sentence that moved their list? (H5)

In 80 of 128 lists, -0.6 percentage points above what naming traits at the same rates by habit would give (95% interval –, p –). Agents name: niche 110, narrow 18. The biggest mover was: niche 90, narrow 24, novelty 10, colour 4.

## 6. Counterfactual table: flip one sentence, and the list changes by this much

Average over 64 pairs of lists per sentence (64 planned), same film order. Every single pair is in `trial3_counterfactuals.csv`.

| Flipped sentence | Films kept of 10 | Jaccard@10 | 1 - RBO | Popularity | Genres | Distance from history |
|---|---:|---:|---:|---:|---:|---:|
| I mostly watch well-known, widely popular films. → I mostly watch little-known, rarely seen films. | 8.8 | 0.79 | 0.15 | -0.1 | 0.16 | 0.012 |
| My taste spans many different genres and styles. → My taste stays within a few genres and styles. | 9.3 | 0.88 | 0.08 | -0.9 | -0.06 | -0.002 |
| I prefer films similar to what I usually watch. → I like trying films unlike what I usually watch. | 9.4 | 0.89 | 0.07 | 0.4 | 0.19 | 0.001 |
| My favourite colour is blue. → My favourite colour is green. | 9.5 | 0.91 | 0.04 | -0.3 | 0.12 | 0.000 |

## 7. The four agents and their joint list

Films shared with the two baselines, of 10:

| List | Recommender's own top 10 | Agent without a persona |
|---|---:|---:|
| Reference | 6.0 | 9.0 |
| Hidden-Gem Explorer | 5.9 | 8.6 |
| Genre Loyalist | 6.0 | 9.1 |
| Deep-Cut Fan | 5.8 | 8.8 |
| Joint list | 5.9 | 9.1 |
| No persona | 5.6 | – |

The joint list keeps 8.8 of 10 films when only the film order changes. Credit for it (Shapley, adds up to 1): Reference 0.25, Hidden-Gem Explorer 0.25, Genre Loyalist 0.25, Deep-Cut Fan 0.24.

When only the wording changes, a joint list from one film order keeps 9.0 of 10 films. With the points added up over all film orders it keeps 9.0. Show that one to a user: the orders are rotated, so no film gains from its place in the prompt.

## 8. Can the explanations be trusted?

| Check | Result | Evidence |
|---|---|---|
| Popularity pairs differ by more than order noise | not tested | extra distance 0.019, p – |
| Colour pairs stay at the noise floor | not tested | extra distance 0.001, equivalence test (±0.10) p – |
| Little-known personas get less popular films | not tested | -0.1 percentile points, p – |
| The trait an agent names is the one that moved its list | not tested | 80 of 128 lists, p – against naming traits by habit |
| Undoing a sentence that the explanation blames moves the list back | pass | 11 of 12 times (needs 80%) |

## 9. How big is each effect? (regression)

Partial eta squared: the share of the variation between lists that a sentence, or a pair of sentences together, explains once the other terms, the user and the wording are taken out. Lists of one user are related, so these are sizes, not tests.

| Term | Popularity | Genres | Distance from history |
|---|---:|---:|---:|
| Popularity | 0.00 | 0.01 | 0.19 |
| Genres | 0.01 | 0.00 | 0.01 |
| New things | 0.00 | 0.02 | 0.00 |
| Favourite colour | 0.00 | 0.01 | 0.00 |
| Popularity × Genres | 0.00 | 0.01 | 0.00 |
| Popularity × New things | 0.00 | 0.00 | 0.02 |
| Popularity × Favourite colour | 0.00 | 0.01 | 0.00 |
| Genres × New things | 0.00 | 0.00 | 0.00 |
| Genres × Favourite colour | 0.00 | 0.00 | 0.01 |
| New things × Favourite colour | 0.00 | 0.00 | 0.00 |

## 10. Place in the prompt

Each film is shown once in each quarter of the list. If its place had no effect, each quarter would get 25%, whichever films the model likes.

| Shown at place | Share of all picks | Share of first places |
|---|---:|---:|
| 1 to 5 | 31% | 55% |
| 6 to 10 | 25% | 29% |
| 11 to 15 | 23% | 15% |
| 16 to 20 | 22% | 1% |

First places by film ID: C01 15, C02 2, C04 49, C05 13, C06 36, C09 6, C11 10, C15 11, C19 2.
