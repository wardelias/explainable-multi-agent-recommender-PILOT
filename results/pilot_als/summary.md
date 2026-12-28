# Board-aligned pilot: results

The original protocol is selected. Candidates and Borda tie-breaking use ALS. The input is results/pilot_als/runs.jsonl.

## 0. Run health

* 160 model calls, 160 valid answers (0 needed a retry), constrained decoding: [True].
* Latency per call: mean 18 s, median 16 s (hardware not recorded in this log).
* Run cells (candidate set x order x wording): 16, of which 16 have all 10 conditions.
* Determinism re-run: 10/10 calls gave exactly the same top-10 as in the grid.

## 1. Manipulation checks (does each sentence move its own metric?)

Mean list metrics per condition (top-10 lists; popularity percentile 100 = most-rated film; genre spread = distinct genres in the 10 films; distance = 1 - cosine similarity to the user's history):

| condition                                   |   mean_pop_pct |   n_popular |   genre_spread |   dist_from_history |
|:--------------------------------------------|---------------:|------------:|---------------:|--------------------:|
| reference                                   |          80.71 |        7.38 |           8.62 |                0.58 |
| flip_niche                                  |          55.42 |        3.19 |           8.38 |                0.55 |
| flip_narrow                                 |          76.92 |        6.69 |           8.38 |                0.57 |
| flip_different                              |          81.73 |        7.5  |           8.62 |                0.57 |
| flip_green                                  |          80.34 |        7.31 |           8.31 |                0.58 |
| hidden_gem                                  |          55.66 |        3.25 |           8.56 |                0.55 |
| genre_loyalist                              |          80.72 |        7.38 |           8.56 |                0.57 |
| deep_cut                                    |          58.64 |        3.75 |           8.75 |                0.54 |
| no_persona                                  |          64.45 |        4.69 |           8.25 |                0.55 |
| neutral                                     |          63.87 |        4.62 |           7.88 |                0.55 |
| all 20 candidates (random-pick expectation) |          66.91 |       10    |          13    |                0.58 |
| recommender baseline (ALS top-10)           |          78.55 |        7    |           9    |                0.58 |

Paired change when one sentence is flipped (flipped list minus Reference list, same cell):

| flip                        | attribute   | metric            | expected   |   mean change | 95% CI           | cells moved as expected   | Wilcoxon p   |
|:----------------------------|:------------|:------------------|:-----------|--------------:|:-----------------|:--------------------------|:-------------|
| reference -> flip_niche     | niche       | mean_pop_pct      | down       |        -25.28 | [-31.15, -19.30] | 16/16                     | <0.001       |
| reference -> flip_niche     | niche       | genre_spread      | no change  |         -0.25 | [-1.12, 0.62]    | -                         | 0.547        |
| reference -> flip_niche     | niche       | dist_from_history | no change  |         -0.03 | [-0.04, -0.01]   | -                         | 0.009        |
| reference -> flip_narrow    | narrow      | mean_pop_pct      | no change  |         -3.78 | [-9.86, 1.79]    | -                         | 0.182        |
| reference -> flip_narrow    | narrow      | genre_spread      | down       |         -0.25 | [-0.94, 0.44]    | 4/16                      | 0.221        |
| reference -> flip_narrow    | narrow      | dist_from_history | no change  |         -0.01 | [-0.01, -0.00]   | -                         | 0.033        |
| reference -> flip_different | novelty     | mean_pop_pct      | no change  |          1.02 | [-2.72, 5.32]    | -                         | 0.285        |
| reference -> flip_different | novelty     | genre_spread      | no change  |          0    | [-0.31, 0.38]    | -                         | 1.000        |
| reference -> flip_different | novelty     | dist_from_history | up         |         -0    | [-0.01, 0.00]    | 3/16                      | 0.943        |
| reference -> flip_green     | colour      | mean_pop_pct      | no change  |         -0.36 | [-2.66, 1.78]    | -                         | 0.866        |
| reference -> flip_green     | colour      | genre_spread      | no change  |         -0.31 | [-0.62, -0.06]   | -                         | 0.059        |
| reference -> flip_green     | colour      | dist_from_history | no change  |          0    | [-0.00, 0.01]    | -                         | 0.310        |

## 2. Noise floor and overlap rows

Noise floor = the same persona at two different candidate orders (same set, same wording). Greedy decoding, so order is the only thing that changed.

| condition      |   pairs |   Jaccard |   RBO |   1-RBO |
|:---------------|--------:|----------:|------:|--------:|
| reference      |      24 |      0.57 |  0.55 |    0.45 |
| flip_niche     |      24 |      0.6  |  0.57 |    0.43 |
| flip_narrow    |      24 |      0.5  |  0.45 |    0.55 |
| flip_different |      24 |      0.55 |  0.49 |    0.51 |
| flip_green     |      24 |      0.57 |  0.52 |    0.48 |
| hidden_gem     |      24 |      0.58 |  0.58 |    0.42 |
| genre_loyalist |      24 |      0.55 |  0.49 |    0.51 |
| deep_cut       |      24 |      0.57 |  0.55 |    0.45 |
| no_persona     |      24 |      0.51 |  0.46 |    0.54 |
| neutral        |      24 |      0.51 |  0.53 |    0.47 |

Overlap rows per flipped attribute (Reference vs one-sentence flip). "Same order" isolates the sentence; "other order" adds the order noise on top:

| attribute   | pair type                           |   pairs |   Jaccard |   RBO | RBO 95% CI   |
|:------------|:------------------------------------|--------:|----------:|------:|:-------------|
| niche       | within reference (other order)      |      24 |      0.57 |  0.55 | [0.50, 0.60] |
| niche       | within flip_niche (other order)     |      24 |      0.6  |  0.57 | [0.52, 0.62] |
| niche       | between, same order                 |      16 |      0.36 |  0.28 | [0.22, 0.33] |
| niche       | between, other order                |      48 |      0.33 |  0.26 | [0.23, 0.29] |
| narrow      | within reference (other order)      |      24 |      0.57 |  0.55 | [0.50, 0.60] |
| narrow      | within flip_narrow (other order)    |      24 |      0.5  |  0.45 | [0.39, 0.51] |
| narrow      | between, same order                 |      16 |      0.76 |  0.79 | [0.68, 0.89] |
| narrow      | between, other order                |      48 |      0.55 |  0.48 | [0.44, 0.52] |
| novelty     | within reference (other order)      |      24 |      0.57 |  0.55 | [0.50, 0.60] |
| novelty     | within flip_different (other order) |      24 |      0.55 |  0.49 | [0.42, 0.56] |
| novelty     | between, same order                 |      16 |      0.78 |  0.81 | [0.70, 0.90] |
| novelty     | between, other order                |      48 |      0.57 |  0.53 | [0.49, 0.56] |
| colour      | within reference (other order)      |      24 |      0.57 |  0.55 | [0.50, 0.60] |
| colour      | within flip_green (other order)     |      24 |      0.57 |  0.52 | [0.47, 0.57] |
| colour      | between, same order                 |      16 |      0.88 |  0.92 | [0.89, 0.96] |
| colour      | between, other order                |      48 |      0.57 |  0.53 | [0.50, 0.57] |

## 3. H1: does each attribute change the list beyond the noise floor? Does the placebo not?

* **Same-order 1-RBO** compares the Reference with one changed sentence at a fixed order. Check the repeat runs for variation under identical prompts before interpreting a difference.
* **between, other order** vs **within (noise floor)**: like-for-like comparison, both sides are pairs of lists shown in two different orders. Do not compare the same-order column with the noise floor: the same-order pairs have no order noise in them.
* **perm. p** swaps labels within each complete set, order and wording. Each eligible set and wording has equal weight. Both distance terms use the same different-order pairs.
* **joint p** shares each swap across wordings for the same set and order. It uses only orders complete in both wordings. Each eligible set has equal weight. Each test needs two or more complete orders in a block. The two tests use separate four-attribute Holm families.
* **p vs placebo** compares same-order disagreement with the colour pair in that cell, using a one-sided sign flip with Holm correction across three real attributes.
* These checks are exploratory and conditional on the chosen users and orders. Repeated wordings and cyclic rotations share information. Counting swaps exactly does not establish exchangeability or generalization to new users.
* **Placebo TOST**: is the colour pair's between-minus-within 1-RBO (one value per order pair in each (set, wording) block, 24 values) within +-0.1? Mean 0.006, 90% CI [0.002, 0.009], TOST p = <0.001 (p < 0.05 = equivalent to noise; the values share runs, so p is approximate).

| attribute   |   cells |   same-order 1-RBO | 95% CI       |   between, other order |   within (noise floor) |   between-within (perm. stat) |   joint stat |
|:------------|--------:|-------------------:|:-------------|-----------------------:|-----------------------:|------------------------------:|-------------:|
| niche       |      16 |             0.7236 | [0.67, 0.78] |                 0.74   |                 0.4402 |                        0.2998 |       0.2998 |
| narrow      |      16 |             0.2099 | [0.11, 0.33] |                 0.5187 |                 0.5003 |                        0.0184 |       0.0184 |
| novelty     |      16 |             0.1874 | [0.10, 0.30] |                 0.4724 |                 0.4783 |                       -0.006  |      -0.006  |
| colour      |      16 |             0.0763 | [0.04, 0.11] |                 0.4684 |                 0.4629 |                        0.0055 |       0.0055 |

| attribute   | perm. p   | perm. p (Holm)   | joint p   | joint p (Holm)   | p vs placebo (Holm)   |
|:------------|:----------|:-----------------|:----------|:-----------------|:----------------------|
| niche       | 0.000244  | 0.000977         | 0.015625  | 0.062500         | 0.000046              |
| narrow      | 0.039062  | 0.078125         | 0.156250  | 0.312500         | 0.040527              |
| novelty     | 0.832031  | 0.832031         | 0.828125  | 0.828125         | 0.040527              |
| colour      | 0.015625  | 0.046875         | 0.031250  | 0.093750         | -                     |

An incomplete order lacks one or both labels. An isolated complete order has no other complete order in its block. Joint counts refer to orders shared across wordings. Monte Carlo estimates use (hits + 1) / (draws + 1).

| attribute   | swaps    | method   |   hits |   draws |   used orders |   incomplete |   isolated |   skipped blocks |
|:------------|:---------|:---------|-------:|--------:|--------------:|-------------:|-----------:|-----------------:|
| niche       | separate | exact    |     16 |   65536 |            16 |            0 |          0 |                0 |
| niche       | joint    | exact    |      4 |     256 |             8 |            0 |          0 |                0 |
| narrow      | separate | exact    |   2560 |   65536 |            16 |            0 |          0 |                0 |
| narrow      | joint    | exact    |     40 |     256 |             8 |            0 |          0 |                0 |
| novelty     | separate | exact    |  54528 |   65536 |            16 |            0 |          0 |                0 |
| novelty     | joint    | exact    |    212 |     256 |             8 |            0 |          0 |                0 |
| colour      | separate | exact    |   1024 |   65536 |            16 |            0 |          0 |                0 |
| colour      | joint    | exact    |      8 |     256 |             8 |            0 |          0 |                0 |

## 4. H2: which attribute matters most?

| attribute | same-order 1-RBO | P(strongest) in bootstrap |
|---|---|---|
| niche | 0.724 | 1.00 |
| narrow | 0.210 | 0.00 |
| novelty | 0.187 | 0.00 |
| colour | 0.076 | 0.00 |

OLS on same-order pairs, 1-RBO ~ attribute + wording + candidate set (partial eta squared, ANOVA p):

* attribute: eta2 = 0.69, p = <0.001
* wording: eta2 = 0.00, p = 0.596
* cand_set: eta2 = 0.01, p = 0.528

## 5. H3: is a flip bigger on a distinctive background?

Same sentence flipped, once on the Reference background (mainstream, broad, similar) and once on a background that already has another distinctive trait. Positive difference = the flip matters more on the distinctive background.

| attribute flipped   | background        | pair                             |   1-RBO on Reference background |   1-RBO on this background |   difference | 95% CI         |
|:--------------------|:------------------|:---------------------------------|--------------------------------:|---------------------------:|-------------:|:---------------|
| niche               | novelty=different | flip_different vs hidden_gem     |                           0.724 |                      0.746 |        0.023 | [-0.02, 0.06]  |
| niche               | narrow=narrow     | flip_narrow vs deep_cut          |                           0.724 |                      0.658 |       -0.066 | [-0.13, -0.01] |
| novelty             | niche=niche       | flip_niche vs hidden_gem         |                           0.187 |                      0.162 |       -0.025 | [-0.13, 0.08]  |
| novelty             | narrow=narrow     | flip_narrow vs genre_loyalist    |                           0.187 |                      0.157 |       -0.031 | [-0.15, 0.08]  |
| narrow              | niche=niche       | flip_niche vs deep_cut           |                           0.21  |                      0.079 |       -0.131 | [-0.27, -0.01] |
| narrow              | novelty=different | flip_different vs genre_loyalist |                           0.21  |                      0.167 |       -0.043 | [-0.16, 0.06]  |

## 6. H4: do niche personas get less popular films, and how far?

* Popularity shift, flip_niche minus Reference (same cell): **-25.3** percentile points, 95% CI [-31.3, -19.3], Wilcoxon one-sided p = <0.001.
* Calibration gap between real users (Q4 minus Q1 mainstreaminess): 14.8 points; ratio |shift| / gap = 1.71.
* Largest shift these candidates allow (all 10 least vs all 10 most popular): -56.7 points.
* Default lean (mean popularity percentile of the top-10):

  * no_persona: 64.4
  * neutral: 63.9
  * reference: 80.7
  * flip_niche: 55.4
  * all 20 candidates (random-pick expectation): 66.9
  * recommender baseline (ALS top-10): 78.6

## 7. H5: does the agent's stated key trait match the attribute that changed?

| flipped attribute   |   lists |   flip agent names it |   Reference names it (base rate) |   random guess |
|:--------------------|--------:|----------------------:|---------------------------------:|---------------:|
| niche               |      16 |                  1    |                                1 |            0.2 |
| narrow              |      16 |                  0.12 |                                0 |            0.2 |
| novelty             |      16 |                  0.06 |                                0 |            0.2 |
| colour              |      16 |                  0    |                                0 |            0.2 |

Paired with the Reference in the same cell, over the 3 real attributes: the flipped agent names the changed attribute in 19/48 lists, the Reference names that same attribute in 16/48. Only the flip names it: 3; only the Reference: 0; exact McNemar one-sided p = 0.125. The Reference gives the base rate for naming each trait.

All stated key traits per condition:

| condition      |   narrow |   niche |   none |   novelty |
|:---------------|---------:|--------:|-------:|----------:|
| reference      |        0 |      16 |      0 |         0 |
| flip_niche     |        0 |      16 |      0 |         0 |
| flip_narrow    |        2 |      13 |      0 |         1 |
| flip_different |        1 |      14 |      0 |         1 |
| flip_green     |        0 |      16 |      0 |         0 |
| hidden_gem     |        3 |      13 |      0 |         0 |
| genre_loyalist |        2 |      14 |      0 |         0 |
| deep_cut       |        5 |      11 |      0 |         0 |
| no_persona     |       15 |       0 |      1 |         0 |
| neutral        |       14 |       0 |      0 |         2 |

## 8. Baselines and position checks

| condition      |   Jaccard with recommender top-10 |   RBO with recommender top-10 |   RBO with no-persona list (same cell) |
|:---------------|----------------------------------:|------------------------------:|---------------------------------------:|
| reference      |                              0.39 |                          0.36 |                                   0.42 |
| flip_niche     |                              0.26 |                          0.25 |                                   0.63 |
| flip_narrow    |                              0.37 |                          0.37 |                                   0.49 |
| flip_different |                              0.39 |                          0.37 |                                   0.42 |
| flip_green     |                              0.38 |                          0.38 |                                   0.43 |
| hidden_gem     |                              0.3  |                          0.26 |                                   0.6  |
| genre_loyalist |                              0.39 |                          0.38 |                                   0.44 |
| deep_cut       |                              0.27 |                          0.25 |                                   0.65 |
| no_persona     |                              0.33 |                          0.34 |                                   1    |
| neutral        |                              0.34 |                          0.36 |                                   0.7  |

* First half of the input list supplied 54.31% of all top-10 selections and 100.00% of first picks.
* The most frequent first slot was C07 (34/160). This maximum was selected after observing all slots.
* The format line shows C07. C07 appeared in 84/160 top tens and ranked first in 34/160 (21.25%). A change across protocols alone cannot establish its cause.
* The first pick came from C01-C03 in 0.41 of lists (0.15 if position did not matter). There are 8 distinct candidate orders, so a slot and the film that happens to sit in it cannot be told apart (per-slot counts in analysis.json).
* Persona collapse: 33 of 720 pairs of conditions in the same run cell gave exactly the same top-10 (same films, same order).

## 9. Counterfactual table (board output)

What flipping each sentence of the Reference persona does, averaged over all same-order cells:

| flip (one sentence)                                                                                 |   1-RBO |   Jaccard |   popularity shift |   genre spread change |   distance change |   key trait named |
|:----------------------------------------------------------------------------------------------------|--------:|----------:|-------------------:|----------------------:|------------------:|------------------:|
| I mostly watch well-known, widely popular films. -> I mostly watch little-known, rarely seen films. |    0.72 |      0.36 |             -25.28 |                 -0.25 |             -0.03 |              1    |
| My taste spans many different genres and styles. -> My taste stays within a few genres and styles.  |    0.21 |      0.76 |              -3.78 |                 -0.25 |             -0.01 |              0.12 |
| I prefer films similar to what I usually watch. -> I like trying films unlike what I usually watch. |    0.19 |      0.78 |               1.02 |                  0    |             -0    |              0.06 |
| My favourite colour is blue. -> My favourite colour is green.                                       |    0.08 |      0.88 |              -0.36 |                 -0.31 |              0    |              0    |

## 10. Decision and explanation (4 demo agents, Borda)

The joint list shared an average of 4.69 of 10 films with the ALS baseline across 16 cells. Mean Jaccard was 0.311 and mean RBO was 0.318. These scores measure agreement. User satisfaction requires separate evidence.

Shapley value of each agent for the joint top-10 (v(S) = overlap of Borda(S) with the joint top-10, out of 10; values add up to 1). Mean over cells:

|                     |   mean Shapley |
|:--------------------|---------------:|
| Reference           |          0.257 |
| Hidden-Gem Explorer |          0.248 |
| Genre Loyalist      |          0.232 |
| Deep-Cut Fan        |          0.262 |

Shapley over persona sentences: how much of each demo agent's distance from the Reference (1-RBO) and of its popularity shift comes from each of its flipped sentences (from the single-flip counterfactual runs; no extra model calls). Mean over cells:

| agent               | sentence   |   part of 1-RBO |   part of pop shift (pct points) |
|:--------------------|:-----------|----------------:|---------------------------------:|
| Deep-Cut Fan        | narrow     |           0.097 |                           -0.283 |
| Deep-Cut Fan        | niche      |           0.611 |                          -21.783 |
| Genre Loyalist      | narrow     |           0.119 |                           -2.397 |
| Genre Loyalist      | novelty    |           0.096 |                            2.41  |
| Hidden-Gem Explorer | niche      |           0.629 |                          -25.679 |
| Hidden-Gem Explorer | novelty    |           0.092 |                            0.628 |

Flip-back test: undo one of the agent's flipped sentences (a run that exists in the grid). Share of cells in which the list moved closer to the Reference:

| agent               | undo    |   moved closer |
|:--------------------|:--------|---------------:|
| Deep-Cut Fan        | narrow  |           0.12 |
| Deep-Cut Fan        | niche   |           0.94 |
| Genre Loyalist      | narrow  |           0.38 |
| Genre Loyalist      | novelty |           0.38 |
| Hidden-Gem Explorer | niche   |           0.94 |
| Hidden-Gem Explorer | novelty |           0.44 |

## 11. Faithfulness checks (board frame 3)

These checks describe this sample. Check 1 uses separate wording swaps. Read the joint sensitivity result beside it before drawing a conclusion.

| check | result | evidence |
|---|---|---|
| 1. Popularity exceeds order noise under separate wording swaps | PASS | between minus within 1-RBO 0.30 (other-order pairs, like for like), separate Holm p 0.000977, joint sensitivity Holm p 0.062500 |
| 2. Placebo pairs stay at the noise floor | PASS | between minus within 1-RBO 0.006, 90% CI [0.002, 0.009], TOST p <0.001 (margin +-0.1) |
| 3. Niche lists are less popular | PASS | shift -25.3 pct points, CI [-31.3, -19.3] |
| 4. Stated key trait matches the attribute that changed (beyond the Reference's base rate) | NOT ENOUGH DATA | flip names it 19/48, Reference names the same attribute 16/48; McNemar p 0.125 |
| 5. Flip-back: undoing a sentence the explanation says mattered moves the list back | FAIL | 43/54 claimed sentences moved the list back (pass >= 80%); explanation and flip-back agree in 80% of all cases |
