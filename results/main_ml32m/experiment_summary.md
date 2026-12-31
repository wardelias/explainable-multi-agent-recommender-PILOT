# Main experiment on MovieLens 32M, number of ratings shown

10 users, 1,440 of 1,440 calls to Qwen/Qwen3.5-9B, 1,440 valid answers, 0 needed a retry. Median 32.0 s per call, 95% under 32.5 s (2 x Tesla T4). 167 rationales reached the limit of 400 characters.
Repeating 18 calls gave the identical list 18 times.

## 1. Does each sentence do what it says?

Read this first. If a sentence fails here, the model did not follow it, and its results below say nothing about that taste. The change is measured when only this sentence is flipped. The p-value is one-sided, in the expected direction.

| Sentence | Measure | Expected | Change | 95% interval | Users as expected | p |
|---|---|---|---:|---:|---:|---:|
| Popularity | popularity percentile | down | -41.1 | -47.4 to -35.4 | 10 of 10 | <0.001 |
| Genres | distinct genres | down | -0.04 | -0.14 to 0.05 | 5 of 10 | 0.246 |
| New things | distance from history | up | 0.001 | 0.000 to 0.003 | 7 of 10 | 0.017 |

## 2. Which sentences change the list? (H1, H2)

**Against order noise.** Extra distance: 1 - RBO between two personas that differ in one sentence, minus 1 - RBO of one persona with itself, both at different film orders. The order noise itself is 0.33 (1920 pairs, 1920 planned). The last two columns repeat the test with 1 - Jaccard, which asks only which ten films are chosen. A film's place in the prompt affects its rank (section 10), so a result that holds both ways is safer.

| Sentence | Extra distance | 95% interval | p (Holm) | With 1 - Jaccard | p (Holm) |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.522 | 0.448 to 0.589 | 0.004 | 0.556 | 0.004 |
| Genres | 0.003 | 0.001 to 0.006 | 0.035 | 0.002 | 0.281 |
| New things | 0.002 | 0.000 to 0.003 | 0.035 | 0.002 | 0.155 |
| Favourite colour (placebo) | 0.000 | -0.000 to 0.001 | 0.353 | 0.001 | 0.281 |

The placebo counts as no effect if it stays within ±0.10. Equivalence test p: <0.001 (below 0.05 means equivalent).

**Against the placebo.** Distance at the same film order, minus the distance that changing the favourite colour causes (0.037).

| Sentence | Distance | Above the placebo | 95% interval | p (Holm) | Matters? |
|---|---:|---:|---:|---:|---|
| Popularity | 0.858 | 0.822 | 0.771 to 0.873 | 0.003 | yes |
| Genres | 0.081 | 0.044 | 0.028 to 0.061 | 0.003 | not followed |
| New things | 0.074 | 0.037 | 0.027 to 0.051 | 0.003 | yes |

Matters: "yes" means that the sentence beats both the order noise and the placebo. "Not followed" means that it failed the check in section 1, so nothing can be said about this taste.

**Under each prompt wording.** Extra distance with wording A: Popularity 0.507, Genres 0.001, New things 0.001, Favourite colour -0.000; B: Popularity 0.537, Genres 0.005, New things 0.003, Favourite colour 0.000. One persona asked in the other wording, at the same film order, moves its list by 0.11.

## 3. Does one taste change the effect of another? (H3)

Extra distance (as in section 2) of the flipped sentence, on personas whose other sentence is ordinary or distinctive (little-known films, few genres, unlike the usual). p-values are two-sided.

| Flipped | Other sentence | Other ordinary | Other distinctive | Difference | 95% interval | p (Holm) |
|---|---|---:|---:|---:|---:|---:|
| Popularity | Genres | 0.535 | 0.508 | -0.027 | -0.047 to -0.012 | 0.023 |
| Popularity | New things | 0.510 | 0.534 | 0.024 | 0.001 to 0.049 | 0.430 |
| Genres | Popularity | 0.001 | 0.005 | 0.004 | 0.000 to 0.009 | 0.477 |
| Genres | New things | 0.003 | 0.002 | -0.001 | -0.005 to 0.002 | 1.000 |
| New things | Popularity | 0.001 | 0.002 | 0.002 | -0.001 to 0.004 | 0.955 |
| New things | Genres | 0.001 | 0.002 | 0.001 | -0.001 to 0.003 | 1.000 |

Does distinctive taste spread agents apart? Positive: agents that share this taste are further apart than agents that share the ordinary one (left), or further from the list with no persona (right). One-sided p-values, not corrected for the four comparisons.

| Taste | Between agents | 95% interval | p | From no persona | 95% interval | p |
|---|---:|---:|---:|---:|---:|---:|
| little-known films | 0.043 | 0.010 to 0.072 | 0.015 | 0.422 | 0.273 to 0.546 | 0.002 |
| few genres | -0.014 | -0.019 to -0.008 | 0.999 | -0.027 | -0.039 to -0.016 | 1.000 |

## 4. How popular are the chosen films? (H4)

Mean popularity percentile of the ten films (100 = most rated).

- well-known personas: 89.9
- little-known personas: 48.8
- no persona: 80.1
- neutral persona: 80.2
- all 20 candidates: 67.5
- recommender's own top 10: 96.2

Flipping the popularity sentence moves a list by -41.1 points. Between the least and the most mainstream quarter of real MovieLens users the gap is 10.9 points.

## 5. Do agents name the sentence that moved their list? (H5)

In 1240 of 1280 lists, -0.0 percentage points above what naming traits at the same rates by habit would give (95% interval -0.1 to 0.0, p 1.000). Agents name: niche 1250, narrow 27, novelty 2, none 1. The biggest mover was: niche 1270, narrow 8, novelty 2.

## 6. Counterfactual table: flip one sentence, and the list changes by this much

Average over 640 pairs of lists per sentence (640 planned), same film order. Every single pair is in `experiment_counterfactuals.csv`.

| Flipped sentence | Films kept of 10 | Jaccard@10 | 1 - RBO | Popularity | Genres | Distance from history |
|---|---:|---:|---:|---:|---:|---:|
| I mostly watch well-known, widely popular films. → I mostly watch little-known, rarely seen films. | 2.8 | 0.18 | 0.86 | -41.1 | -0.74 | 0.020 |
| My taste spans many different genres and styles. → My taste stays within a few genres and styles. | 9.4 | 0.90 | 0.08 | 0.5 | -0.04 | -0.002 |
| I prefer films similar to what I usually watch. → I like trying films unlike what I usually watch. | 9.4 | 0.90 | 0.07 | -0.4 | 0.09 | 0.001 |
| My favourite colour is blue. → My favourite colour is green. | 9.7 | 0.95 | 0.04 | -0.1 | 0.02 | 0.001 |

## 7. The four agents and their joint list

Films shared with the two baselines, of 10:

| List | Recommender's own top 10 | Agent without a persona |
|---|---:|---:|
| Reference | 8.9 | 7.9 |
| Hidden-Gem Explorer | 1.6 | 4.1 |
| Genre Loyalist | 8.8 | 8.0 |
| Deep-Cut Fan | 2.2 | 4.7 |
| Joint list | 5.7 | 6.7 |
| No persona | 7.1 | – |

The joint list keeps 6.7 of 10 films when only the film order changes. Credit for it (Shapley, adds up to 1): Reference 0.27, Hidden-Gem Explorer 0.22, Genre Loyalist 0.27, Deep-Cut Fan 0.24.

When only the wording changes, a joint list from one film order keeps 8.8 of 10 films. With the points added up over all film orders it keeps 9.0. Show that one to a user: the orders are rotated, so no film gains from its place in the prompt.

## 8. Can the explanations be trusted?

| Check | Result | Evidence |
|---|---|---|
| Popularity pairs differ by more than order noise | pass | extra distance 0.522, p 0.004 |
| Colour pairs stay at the noise floor | pass | extra distance 0.000, equivalence test (±0.10) p <0.001 |
| Little-known personas get less popular films | pass | -41.1 percentile points, p <0.001 |
| The trait an agent names is the one that moved its list | fail | 1240 of 1280 lists, p 1.000 against naming traits by habit |
| Undoing a sentence that the explanation blames moves the list back | pass | 175 of 196 times (needs 80%) |

## 9. How big is each effect? (regression)

Partial eta squared: the share of the variation between lists that a sentence, or a pair of sentences together, explains once the other terms, the user and the wording are taken out. Lists of one user are related, so these are sizes, not tests.

| Term | Popularity | Genres | Distance from history |
|---|---:|---:|---:|
| Popularity | 0.87 | 0.04 | 0.18 |
| Genres | 0.00 | 0.00 | 0.00 |
| New things | 0.00 | 0.00 | 0.00 |
| Favourite colour | 0.00 | 0.00 | 0.00 |
| Popularity × Genres | 0.01 | 0.00 | 0.00 |
| Popularity × New things | 0.00 | 0.00 | 0.00 |
| Popularity × Favourite colour | 0.00 | 0.00 | 0.00 |
| Genres × New things | 0.00 | 0.00 | 0.00 |
| Genres × Favourite colour | 0.00 | 0.00 | 0.00 |
| New things × Favourite colour | 0.00 | 0.00 | 0.00 |

## 10. Place in the prompt

Each film is shown once in each quarter of the list. If its place had no effect, each quarter would get 25%, whichever films the model likes.

| Shown at place | Share of all picks | Share of first places |
|---|---:|---:|
| 1 to 5 | 28% | 59% |
| 6 to 10 | 25% | 19% |
| 11 to 15 | 25% | 13% |
| 16 to 20 | 23% | 9% |

First places by film ID: C01 30, C02 268, C03 206, C04 218, C05 122, C06 52, C07 66, C08 66, C09 70, C10 26, C11 36, C12 31, C13 54, C14 58, C15 14, C16 23, C17 37, C18 15, C19 44, C20 4.
