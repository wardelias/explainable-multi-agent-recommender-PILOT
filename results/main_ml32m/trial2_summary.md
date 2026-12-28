# Trial 2 on MovieLens 32M, films labelled A to T

1 user, 108 of 108 calls to Qwen/Qwen3.5-4B, 108 valid answers, 0 needed a retry. Median 23.7 s per call, 95% under 24.4 s (Tesla T4). 1 rationale reached the limit of 400 characters.
Repeating 18 calls gave the identical list 18 times.

**One user only, so there are no tests or intervals.**

## 1. Does each sentence do what it says?

Read this first. If a sentence fails here, the model did not follow it, and its results below say nothing about that taste. The change is measured when only this sentence is flipped. The p-value is one-sided, in the expected direction.

| Sentence | Measure | Expected | Change | 95% interval | Users as expected | p |
|---|---|---|---:|---:|---:|---:|
| Popularity | popularity percentile | down | -4.2 | – | 1 of 1 | – |
| Genres | distinct genres | down | -0.02 | – | 1 of 1 | – |
| New things | distance from history | up | 0.001 | – | 1 of 1 | – |

## 2. Which sentences change the list? (H1, H2)

**Against order noise.** Extra distance: 1 - RBO between two personas that differ in one sentence, minus 1 - RBO of one persona with itself, both at different film orders. The order noise itself is 0.37 (96 pairs, 96 planned). The last two columns repeat the test with 1 - Jaccard, which asks only which ten films are chosen. A film's place in the prompt affects its rank (section 10), so a result that holds both ways is safer.

| Sentence | Extra distance | 95% interval | p (Holm) | With 1 - Jaccard | p (Holm) |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.189 | – | – | 0.066 | – |
| Genres | 0.027 | – | – | 0.013 | – |
| New things | 0.006 | – | – | 0.003 | – |
| Favourite colour (placebo) | -0.001 | – | – | -0.005 | – |

The placebo counts as no effect if it stays within ±0.10. Equivalence test p: – (below 0.05 means equivalent).

**Against the placebo.** Distance at the same film order, minus the distance that changing the favourite colour causes (0.077).

| Sentence | Distance | Above the placebo | 95% interval | p (Holm) | Matters? |
|---|---:|---:|---:|---:|---|
| Popularity | 0.550 | 0.472 | – | – | not tested |
| Genres | 0.194 | 0.117 | – | – | not tested |
| New things | 0.158 | 0.080 | – | – | not tested |

Matters: "yes" means that the sentence beats both the order noise and the placebo. "Not followed" means that it failed the check in section 1, so nothing can be said about this taste.

**Under each prompt wording.** Extra distance with wording A: Popularity 0.154, Genres 0.036, New things 0.007, Favourite colour -0.003; B: Popularity 0.224, Genres 0.018, New things 0.006, Favourite colour 0.001. One persona asked in the other wording, at the same film order, moves its list by 0.15.

## 3. Does one taste change the effect of another? (H3)

Extra distance (as in section 2) of the flipped sentence, on personas whose other sentence is ordinary or distinctive (little-known films, few genres, unlike the usual). p-values are two-sided.

| Flipped | Other sentence | Other ordinary | Other distinctive | Difference | 95% interval | p (Holm) |
|---|---|---:|---:|---:|---:|---:|
| Popularity | Genres | 0.309 | 0.069 | -0.240 | – | – |
| Popularity | New things | 0.137 | 0.241 | 0.104 | – | – |
| Genres | Popularity | 0.000 | 0.054 | 0.054 | – | – |
| Genres | New things | 0.024 | 0.030 | 0.006 | – | – |
| New things | Popularity | 0.000 | 0.012 | 0.012 | – | – |
| New things | Genres | 0.005 | 0.008 | 0.003 | – | – |

Does distinctive taste spread agents apart? Positive: agents that share this taste are further apart than agents that share the ordinary one (left), or further from the list with no persona (right). One-sided p-values, not corrected for the four comparisons.

| Taste | Between agents | 95% interval | p | From no persona | 95% interval | p |
|---|---:|---:|---:|---:|---:|---:|
| little-known films | 0.243 | – | – | 0.480 | – | – |
| few genres | -0.086 | – | – | -0.154 | – | – |

## 4. How popular are the chosen films? (H4)

Mean popularity percentile of the ten films (100 = most rated).

- well-known personas: 73.4
- little-known personas: 69.2
- no persona: 71.2
- neutral persona: 72.7
- all 20 candidates: 70.8
- recommender's own top 10: 97.6

Flipping the popularity sentence moves a list by -4.2 points. Between the least and the most mainstream quarter of real MovieLens users the gap is 10.9 points.

## 5. Do agents name the sentence that moved their list? (H5)

In 69 of 96 lists, 9.0 percentage points above what naming traits at the same rates by habit would give (95% interval –, p –). Agents name: niche 72, narrow 23, novelty 1. The biggest mover was: niche 76, narrow 14, novelty 4, colour 2.

## 6. Counterfactual table: flip one sentence, and the list changes by this much

Average over 48 pairs of lists per sentence (48 planned), same film order. Every single pair is in `trial2_counterfactuals.csv`.

| Flipped sentence | Films kept of 10 | Jaccard@10 | 1 - RBO | Popularity | Genres | Distance from history |
|---|---:|---:|---:|---:|---:|---:|
| I mostly watch well-known, widely popular films. → I mostly watch little-known, rarely seen films. | 6.2 | 0.50 | 0.55 | -4.2 | -0.40 | -0.002 |
| My taste spans many different genres and styles. → My taste stays within a few genres and styles. | 8.4 | 0.77 | 0.19 | 1.9 | -0.02 | 0.005 |
| I prefer films similar to what I usually watch. → I like trying films unlike what I usually watch. | 8.6 | 0.79 | 0.16 | -1.9 | 0.19 | 0.001 |
| My favourite colour is blue. → My favourite colour is green. | 9.3 | 0.89 | 0.08 | 0.1 | 0.02 | 0.002 |

## 7. The four agents and their joint list

Films shared with the two baselines, of 10:

| List | Recommender's own top 10 | Agent without a persona |
|---|---:|---:|
| Reference | 5.7 | 9.0 |
| Hidden-Gem Explorer | 3.8 | 4.3 |
| Genre Loyalist | 5.7 | 9.3 |
| Deep-Cut Fan | 5.3 | 7.7 |
| Joint list | 5.0 | 7.8 |
| No persona | 5.2 | – |

The joint list keeps 7.7 of 10 films when only the film order changes. Credit for it (Shapley, adds up to 1): Reference 0.26, Hidden-Gem Explorer 0.22, Genre Loyalist 0.27, Deep-Cut Fan 0.25.

When only the wording changes, a joint list from one film order keeps 9.0 of 10 films. With the points added up over all film orders it keeps 9.0.

## 8. Can the explanations be trusted?

| Check | Result | Evidence |
|---|---|---|
| Popularity pairs differ by more than order noise | not tested | extra distance 0.189, p – |
| Colour pairs stay at the noise floor | not tested | extra distance -0.001, equivalence test (±0.10) p – |
| Little-known personas get less popular films | not tested | -4.2 percentile points, p – |
| The trait an agent names is the one that moved its list | not tested | 69 of 96 lists, p – against naming traits by habit |
| Undoing a sentence that the explanation blames moves the list back | pass | 14 of 14 times (needs 80%) |

## 9. How big is each effect? (regression)

Partial eta squared: the share of the variation between lists that a sentence, or a pair of sentences together, explains once the other terms, the user and the wording are taken out. Lists of one user are related, so these are sizes, not tests.

| Term | Popularity | Genres | Distance from history |
|---|---:|---:|---:|
| Popularity | 0.16 | 0.05 | 0.00 |
| Genres | 0.04 | 0.00 | 0.02 |
| New things | 0.04 | 0.01 | 0.00 |
| Favourite colour | 0.00 | 0.00 | 0.00 |
| Popularity × Genres | 0.08 | 0.02 | 0.03 |
| Popularity × New things | 0.06 | 0.00 | 0.00 |
| Popularity × Favourite colour | 0.00 | 0.00 | 0.00 |
| Genres × New things | 0.01 | 0.00 | 0.00 |
| Genres × Favourite colour | 0.00 | 0.00 | 0.00 |
| New things × Favourite colour | 0.00 | 0.01 | 0.00 |

## 10. Place in the prompt

Each quarter of the list holds 25% of the films. The orders are shuffled, so with one user the shares also depend on where the favourites of the model happen to stand.

| Shown at place | Share of all picks | Share of first places |
|---|---:|---:|
| 1 to 5 | 29% | 99% |
| 6 to 10 | 25% | 1% |
| 11 to 15 | 23% | 0% |
| 16 to 20 | 22% | 0% |

First places by film ID: A 27, B 24, D 28, E 28, I 1.
