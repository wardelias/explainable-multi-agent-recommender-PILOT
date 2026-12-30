# Trial 4 on MovieLens 32M, number of ratings shown

1 user, 144 of 144 calls to Qwen/Qwen3.5-9B, 144 valid answers, 0 needed a retry. Median 31.9 s per call, 95% under 32.5 s (2 x Tesla T4). 20 rationales reached the limit of 400 characters.
The repeat check has not been run.

**One user only, so there are no tests or intervals.**

## 1. Does each sentence do what it says?

Read this first. If a sentence fails here, the model did not follow it, and its results below say nothing about that taste. The change is measured when only this sentence is flipped. The p-value is one-sided, in the expected direction.

| Sentence | Measure | Expected | Change | 95% interval | Users as expected | p |
|---|---|---|---:|---:|---:|---:|
| Popularity | popularity percentile | down | -37.1 | – | 1 of 1 | – |
| Genres | distinct genres | down | -0.16 | – | 1 of 1 | – |
| New things | distance from history | up | 0.001 | – | 1 of 1 | – |

## 2. Which sentences change the list? (H1, H2)

**Against order noise.** Extra distance: 1 - RBO between two personas that differ in one sentence, minus 1 - RBO of one persona with itself, both at different film orders. The order noise itself is 0.37 (192 pairs, 192 planned). The last two columns repeat the test with 1 - Jaccard, which asks only which ten films are chosen. A film's place in the prompt affects its rank (section 10), so a result that holds both ways is safer.

| Sentence | Extra distance | 95% interval | p (Holm) | With 1 - Jaccard | p (Holm) |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.463 | – | – | 0.514 | – |
| Genres | 0.004 | – | – | 0.000 | – |
| New things | 0.001 | – | – | -0.000 | – |
| Favourite colour (placebo) | 0.000 | – | – | 0.001 | – |

The placebo counts as no effect if it stays within ±0.10. Equivalence test p: – (below 0.05 means equivalent).

**Against the placebo.** Distance at the same film order, minus the distance that changing the favourite colour causes (0.038).

| Sentence | Distance | Above the placebo | 95% interval | p (Holm) | Matters? |
|---|---:|---:|---:|---:|---|
| Popularity | 0.821 | 0.782 | – | – | not tested |
| Genres | 0.133 | 0.094 | – | – | not tested |
| New things | 0.095 | 0.056 | – | – | not tested |

Matters: "yes" means that the sentence beats both the order noise and the placebo. "Not followed" means that it failed the check in section 1, so nothing can be said about this taste.

**Under each prompt wording.** Extra distance with wording A: Popularity 0.472, Genres 0.007, New things 0.001, Favourite colour -0.000; B: Popularity 0.453, Genres 0.001, New things 0.000, Favourite colour 0.001. One persona asked in the other wording, at the same film order, moves its list by 0.16.

## 3. Does one taste change the effect of another? (H3)

Extra distance (as in section 2) of the flipped sentence, on personas whose other sentence is ordinary or distinctive (little-known films, few genres, unlike the usual). p-values are two-sided.

| Flipped | Other sentence | Other ordinary | Other distinctive | Difference | 95% interval | p (Holm) |
|---|---|---:|---:|---:|---:|---:|
| Popularity | Genres | 0.498 | 0.427 | -0.070 | – | – |
| Popularity | New things | 0.439 | 0.486 | 0.047 | – | – |
| Genres | Popularity | 0.003 | 0.005 | 0.001 | – | – |
| Genres | New things | 0.005 | 0.003 | -0.003 | – | – |
| New things | Popularity | -0.001 | 0.003 | 0.004 | – | – |
| New things | Genres | -0.001 | 0.002 | 0.003 | – | – |

Does distinctive taste spread agents apart? Positive: agents that share this taste are further apart than agents that share the ordinary one (left), or further from the list with no persona (right). One-sided p-values, not corrected for the four comparisons.

| Taste | Between agents | 95% interval | p | From no persona | 95% interval | p |
|---|---:|---:|---:|---:|---:|---:|
| little-known films | 0.076 | – | – | 0.310 | – | – |
| few genres | -0.027 | – | – | -0.059 | – | – |

## 4. How popular are the chosen films? (H4)

Mean popularity percentile of the ten films (100 = most rated).

- well-known personas: 87.7
- little-known personas: 50.6
- no persona: 77.4
- neutral persona: 78.0
- all 20 candidates: 70.8
- recommender's own top 10: 97.6

Flipping the popularity sentence moves a list by -37.1 points. Between the least and the most mainstream quarter of real MovieLens users the gap is 10.9 points.

## 5. Do agents name the sentence that moved their list? (H5)

In 126 of 128 lists, 0.0 percentage points above what naming traits at the same rates by habit would give (95% interval –, p –). Agents name: niche 128. The biggest mover was: niche 126, narrow 2.

## 6. Counterfactual table: flip one sentence, and the list changes by this much

Average over 64 pairs of lists per sentence (64 planned), same film order. Every single pair is in `trial4_ratings_counterfactuals.csv`.

| Flipped sentence | Films kept of 10 | Jaccard@10 | 1 - RBO | Popularity | Genres | Distance from history |
|---|---:|---:|---:|---:|---:|---:|
| I mostly watch well-known, widely popular films. → I mostly watch little-known, rarely seen films. | 2.9 | 0.18 | 0.82 | -37.1 | 0.12 | 0.012 |
| My taste spans many different genres and styles. → My taste stays within a few genres and styles. | 9.0 | 0.83 | 0.13 | -0.4 | -0.16 | 0.001 |
| I prefer films similar to what I usually watch. → I like trying films unlike what I usually watch. | 9.3 | 0.88 | 0.09 | -0.1 | 0.06 | 0.001 |
| My favourite colour is blue. → My favourite colour is green. | 9.5 | 0.92 | 0.04 | -0.0 | 0.16 | -0.002 |

## 7. The four agents and their joint list

Films shared with the two baselines, of 10:

| List | Recommender's own top 10 | Agent without a persona |
|---|---:|---:|
| Reference | 8.5 | 7.1 |
| Hidden-Gem Explorer | 1.1 | 4.6 |
| Genre Loyalist | 7.9 | 7.6 |
| Deep-Cut Fan | 1.8 | 5.2 |
| Joint list | 5.4 | 6.9 |
| No persona | 6.2 | – |

The joint list keeps 6.2 of 10 films when only the film order changes. Credit for it (Shapley, adds up to 1): Reference 0.27, Hidden-Gem Explorer 0.22, Genre Loyalist 0.29, Deep-Cut Fan 0.22.

When only the wording changes, a joint list from one film order keeps 8.5 of 10 films. With the points added up over all film orders it keeps 10.0. Show that one to a user: the orders are rotated, so no film gains from its place in the prompt.

## 8. Can the explanations be trusted?

| Check | Result | Evidence |
|---|---|---|
| Popularity pairs differ by more than order noise | not tested | extra distance 0.463, p – |
| Colour pairs stay at the noise floor | not tested | extra distance 0.000, equivalence test (±0.10) p – |
| Little-known personas get less popular films | not tested | -37.1 percentile points, p – |
| The trait an agent names is the one that moved its list | not tested | 126 of 128 lists, p – against naming traits by habit |
| Undoing a sentence that the explanation blames moves the list back | pass | 18 of 19 times (needs 80%) |

## 9. How big is each effect? (regression)

Partial eta squared: the share of the variation between lists that a sentence, or a pair of sentences together, explains once the other terms, the user and the wording are taken out. Lists of one user are related, so these are sizes, not tests.

| Term | Popularity | Genres | Distance from history |
|---|---:|---:|---:|
| Popularity | 0.94 | 0.01 | 0.17 |
| Genres | 0.00 | 0.01 | 0.00 |
| New things | 0.00 | 0.00 | 0.00 |
| Favourite colour | 0.00 | 0.01 | 0.01 |
| Popularity × Genres | 0.05 | 0.01 | 0.02 |
| Popularity × New things | 0.00 | 0.01 | 0.00 |
| Popularity × Favourite colour | 0.00 | 0.00 | 0.00 |
| Genres × New things | 0.01 | 0.00 | 0.00 |
| Genres × Favourite colour | 0.00 | 0.00 | 0.00 |
| New things × Favourite colour | 0.00 | 0.03 | 0.01 |

## 10. Place in the prompt

Each film is shown once in each quarter of the list. If its place had no effect, each quarter would get 25%, whichever films the model likes.

| Shown at place | Share of all picks | Share of first places |
|---|---:|---:|
| 1 to 5 | 29% | 54% |
| 6 to 10 | 26% | 19% |
| 11 to 15 | 22% | 14% |
| 16 to 20 | 23% | 12% |

First places by film ID: C01 6, C02 16, C03 16, C04 20, C05 20, C06 20, C10 8, C15 20, C20 18.
