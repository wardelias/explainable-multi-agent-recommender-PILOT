# Trial 1 on MovieLens 32M

1 user, 108 of 108 calls to Qwen/Qwen3.5-4B, 108 valid answers, 0 needed a retry. Median 24.2 s per call, 95% under 24.9 s (Tesla T4). 1 rationale reached the limit of 400 characters.
Repeating 18 calls gave the identical list 18 times.

**One user only, so there are no tests or intervals.**

## 1. Does each sentence do what it says?

Read this first. If a sentence fails here, the model did not follow it, and its results below say nothing about that taste. The change is measured when only this sentence is flipped. The p-value is one-sided, in the expected direction.

| Sentence | Measure | Expected | Change | 95% interval | Users as expected | p |
|---|---|---|---:|---:|---:|---:|
| Popularity | popularity percentile | down | -8.7 | – | 1 of 1 | – |
| Genres | distinct genres | down | -0.15 | – | 1 of 1 | – |
| New things | distance from history | up | 0.007 | – | 1 of 1 | – |

## 2. Which sentences change the list? (H1, H2)

**Against order noise.** Extra distance: 1 - RBO between two personas that differ in one sentence, minus 1 - RBO of one persona with itself, both at different film orders. The order noise itself is 0.30 (96 pairs, 96 planned). The last two columns repeat the test with 1 - Jaccard, which asks only which ten films are chosen. A film's place in the prompt affects its rank (section 10), so a result that holds both ways is safer.

| Sentence | Extra distance | 95% interval | p (Holm) | With 1 - Jaccard | p (Holm) |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.218 | – | – | 0.131 | – |
| Genres | 0.075 | – | – | 0.066 | – |
| New things | 0.023 | – | – | 0.031 | – |
| Favourite colour (placebo) | 0.007 | – | – | 0.009 | – |

The placebo counts as no effect if it stays within ±0.10. Equivalence test p: – (below 0.05 means equivalent).

**Against the placebo.** Distance at the same film order, minus the distance that changing the favourite colour causes (0.106).

| Sentence | Distance | Above the placebo | 95% interval | p (Holm) | Matters? |
|---|---:|---:|---:|---:|---|
| Popularity | 0.504 | 0.398 | – | – | not tested |
| Genres | 0.246 | 0.139 | – | – | not tested |
| New things | 0.173 | 0.067 | – | – | not tested |

Matters: "yes" means that the sentence beats both the order noise and the placebo. "Not followed" means that it failed the check in section 1, so nothing can be said about this taste.

**Under each prompt wording.** Extra distance with wording A: Popularity 0.189, Genres 0.132, New things 0.018, Favourite colour 0.008; B: Popularity 0.248, Genres 0.019, New things 0.028, Favourite colour 0.007. One persona asked in the other wording, at the same film order, moves its list by 0.22.

## 3. Does one taste change the effect of another? (H3)

Extra distance (as in section 2) of the flipped sentence, on personas whose other sentence is ordinary or distinctive (little-known films, few genres, unlike the usual). p-values are two-sided.

| Flipped | Other sentence | Other ordinary | Other distinctive | Difference | 95% interval | p (Holm) |
|---|---|---:|---:|---:|---:|---:|
| Popularity | Genres | 0.327 | 0.109 | -0.218 | – | – |
| Popularity | New things | 0.141 | 0.296 | 0.155 | – | – |
| Genres | Popularity | 0.001 | 0.150 | 0.149 | – | – |
| Genres | New things | 0.039 | 0.112 | 0.072 | – | – |
| New things | Popularity | 0.001 | 0.045 | 0.044 | – | – |
| New things | Genres | 0.036 | 0.011 | -0.025 | – | – |

Does distinctive taste spread agents apart? Positive: agents that share this taste are further apart than agents that share the ordinary one (left), or further from the list with no persona (right). One-sided p-values, not corrected for the four comparisons.

| Taste | Between agents | 95% interval | p | From no persona | 95% interval | p |
|---|---:|---:|---:|---:|---:|---:|
| little-known films | 0.278 | – | – | 0.453 | – | – |
| few genres | -0.137 | – | – | -0.171 | – | – |

## 4. How popular are the chosen films? (H4)

Mean popularity percentile of the ten films (100 = most rated).

- well-known personas: 72.6
- little-known personas: 63.9
- no persona: 71.6
- neutral persona: 70.8
- all 20 candidates: 70.8
- recommender's own top 10: 97.6

Flipping the popularity sentence moves a list by -8.7 points. Between the least and the most mainstream quarter of real MovieLens users the gap is 10.9 points.

## 5. Do agents name the sentence that moved their list? (H5)

In 69 of 96 lists, 13.8 percentage points above what naming traits at the same rates by habit would give (95% interval –, p –). Agents name: niche 65, narrow 28, novelty 3. The biggest mover was: niche 77, narrow 12, novelty 4, colour 3.

## 6. Counterfactual table: flip one sentence, and the list changes by this much

Average over 48 pairs of lists per sentence (48 planned), same film order. Every single pair is in `trial1_counterfactuals.csv`.

| Flipped sentence | Films kept of 10 | Jaccard@10 | 1 - RBO | Popularity | Genres | Distance from history |
|---|---:|---:|---:|---:|---:|---:|
| I mostly watch well-known, widely popular films. → I mostly watch little-known, rarely seen films. | 6.9 | 0.56 | 0.50 | -8.7 | 0.44 | 0.016 |
| My taste spans many different genres and styles. → My taste stays within a few genres and styles. | 8.1 | 0.71 | 0.25 | 1.7 | -0.15 | -0.002 |
| I prefer films similar to what I usually watch. → I like trying films unlike what I usually watch. | 8.5 | 0.77 | 0.17 | -3.4 | 0.40 | 0.007 |
| My favourite colour is blue. → My favourite colour is green. | 8.8 | 0.82 | 0.11 | 0.9 | 0.06 | 0.001 |

## 7. The four agents and their joint list

Films shared with the two baselines, of 10:

| List | Recommender's own top 10 | Agent without a persona |
|---|---:|---:|
| Reference | 6.0 | 9.3 |
| Hidden-Gem Explorer | 2.7 | 4.5 |
| Genre Loyalist | 5.3 | 9.8 |
| Deep-Cut Fan | 4.5 | 7.8 |
| Joint list | 4.7 | 8.7 |
| No persona | 5.3 | – |

The joint list keeps 7.5 of 10 films when only the film order changes. Credit for it (Shapley, adds up to 1): Reference 0.28, Hidden-Gem Explorer 0.15, Genre Loyalist 0.30, Deep-Cut Fan 0.27.

When only the wording changes, a joint list from one film order keeps 8.3 of 10 films. With the points added up over all film orders it keeps 9.0.

## 8. Can the explanations be trusted?

| Check | Result | Evidence |
|---|---|---|
| Popularity pairs differ by more than order noise | not tested | extra distance 0.218, p – |
| Colour pairs stay at the noise floor | not tested | extra distance 0.007, equivalence test (±0.10) p – |
| Little-known personas get less popular films | not tested | -8.7 percentile points, p – |
| The trait an agent names is the one that moved its list | not tested | 69 of 96 lists, p – against naming traits by habit |
| Undoing a sentence that the explanation blames moves the list back | pass | 15 of 15 times (needs 80%) |

## 9. How big is each effect? (regression)

Partial eta squared: the share of the variation between lists that a sentence, or a pair of sentences together, explains once the other terms, the user and the wording are taken out. Lists of one user are related, so these are sizes, not tests.

| Term | Popularity | Genres | Distance from history |
|---|---:|---:|---:|
| Popularity | 0.58 | 0.06 | 0.30 |
| Genres | 0.05 | 0.01 | 0.01 |
| New things | 0.18 | 0.05 | 0.09 |
| Favourite colour | 0.02 | 0.00 | 0.00 |
| Popularity × Genres | 0.20 | 0.00 | 0.01 |
| Popularity × New things | 0.08 | 0.05 | 0.15 |
| Popularity × Favourite colour | 0.03 | 0.00 | 0.01 |
| Genres × New things | 0.03 | 0.01 | 0.00 |
| Genres × Favourite colour | 0.00 | 0.01 | 0.00 |
| New things × Favourite colour | 0.00 | 0.00 | 0.00 |

## 10. Place in the prompt

Each quarter of the list holds 25% of the films. The orders are shuffled, so with one user the shares also depend on where the favourites of the model happen to stand.

| Shown at place | Share of all picks | Share of first places |
|---|---:|---:|
| 1 to 5 | 28% | 100% |
| 6 to 10 | 28% | 0% |
| 11 to 15 | 19% | 0% |
| 16 to 20 | 25% | 0% |

First places by film ID: C01 17, C02 35, C03 2, C04 26, C05 28.
