# Pilot: does one persona sentence change the list more than noise?

**Code:** https://github.com/wardelias/explainable-multi-agent-recommender-PILOT

**Minimal pilot** (MovieLens 1M, Qwen3.5-4B, greedy, 20 candidates, mainstream vs niche, 3 shuffled orders, 6 calls, all valid JSON):

| Comparison | Pairs | Jaccard@10 | RBO |
|---|---:|---:|---:|
| Mainstream vs itself (noise) | 3 | 0.67 | 0.69 |
| Niche vs itself (noise) | 3 | 0.67 | 0.60 |
| Mainstream vs niche | 9 | 0.39 | 0.37 |

Every same-persona pair was more similar than every cross-persona pair.

**Extended pilot** (2 users, 10 conditions, 4 orders, 2 wordings; 160 calls per candidate generator, all valid). "Extra disagreement" is 1-RBO between personas minus 1-RBO from order noise.

| Sentence changed | Content candidates | ALS candidates |
|---|---:|---:|
| Popularity (mainstream to niche) | 0.339 | 0.300 |
| Breadth | 0.015 | 0.018 |
| Novelty | 0.061 | -0.006 |
| Favourite colour (placebo) | 0.013 | 0.006 |

- The popularity sentence had a clear effect with both generators. It lowered mean popularity percentile by 13.7 points (content) and 25.3 (ALS), in 16 of 16 matched cells each.
- The smaller novelty effect seen with content candidates did not appear with ALS.
- Agents' stated reasons were not reliable evidence: with ALS, the reference persona also named popularity in all 16 lists.

**Limits.** Exploratory: 2 users and one small model. With wordings treated jointly, the popularity test is p = 0.0625 after correction. The two generators were run on different hardware (CPU and Colab GPU). Repeating 10 calls gave the identical list 10 of 10 times with each generator. In all 320 answers, first place went to one of the films labelled C01 to C09, so the label or the place in the list affects the ranking too. No claim about recommendation accuracy.
