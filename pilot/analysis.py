"""Analysis of the board-aligned pilot (board frame 2: metrics, statistics, H1-H5).

Usage:  python -m pilot.analysis      (reads results/pilot/*.jsonl, writes summary.md + analysis.json)

Order of the analysis follows the board: manipulation checks first, then the
noise floor, then the hypotheses. It works on partial data too (e.g. while the
grid is still running): every number uses the cells that exist.

Pair types (the vocabulary used everywhere below):
  * noise floor     - same persona, same candidate set and wording, other order
  * same-order pair - two personas that differ in one sentence, same set/order/wording
  * diff-order pair - the same two personas, but at two different orders
"""

import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd

from pilot import config as C
from pilot.explain import condition_with_flips, explain_cell
from pilot.metrics import jaccard, list_metrics, pair_metrics, rbo
from pilot.personas import differing_slots
from pilot.tracking import RunStore

RNG_SEED = 2024
N_PERM = 200_000
N_BOOT = 5_000
TOST_MARGIN = 0.10
CLAIM_THRESHOLD = 0.10  # an explanation "claims" a sentence mattered if its Shapley part of 1-RBO >= 0.10
# TOST_MARGIN: the placebo counts as "at the noise floor" if between-minus-within 1-RBO is within +-0.10
SLOT_METRIC = {  # manipulation check: which list metric each sentence should move, and which way
    "niche": ("mean_pop_pct", "down"),
    "narrow": ("genre_spread", "down"),
    "novelty": ("dist_from_history", "up"),
    "colour": (None, None),
}


# ------------------------------------------------------------------ loading
def load():
    sets = json.loads((C.OUT_DIR / "candidate_sets.json").read_text())
    films = {i: {c["movie_id"]: c for c in s["candidates"]} for i, s in enumerate(sets["sets"])}
    runs = [r for r in RunStore(C.OUT_DIR / "runs.jsonl").records()]
    lists = {}  # (set, order, wording) -> {condition: ranking}
    for r in runs:
        if r["valid"]:
            lists.setdefault((r["set_idx"], r["order_idx"], r["wording"]), {})[r["condition"]] = r["ranking"]
    return sets, films, runs, lists


def cells_with(lists, *conds):
    return sorted(k for k, v in lists.items() if all(c in v for c in conds))


def blocks(lists):
    return sorted({(s, w) for s, _, w in lists})


# ------------------------------------------------------------------ pair tables
PAIR_COLS = ["set", "order", "wording", "jaccard", "rbo", "disagreement", "pop_shift"]


def pairs_df(rows=()) -> pd.DataFrame:
    """Pair table that keeps its columns even when there are no pairs yet."""
    return pd.DataFrame(list(rows), columns=PAIR_COLS)


def noise_floor(lists, films, cond):
    rows = []
    for s, w in blocks(lists):
        orders = sorted(o for (s2, o, w2), v in lists.items() if (s2, w2) == (s, w) and cond in v)
        for i, j in itertools.combinations(orders, 2):
            rows.append({"set": s, "wording": w, **pair_metrics(lists[(s, i, w)][cond], lists[(s, j, w)][cond], films[s])})
    return pairs_df(rows)


def same_order_pairs(lists, films, a, b):
    rows = []
    for s, o, w in cells_with(lists, a, b):
        rows.append({"set": s, "order": o, "wording": w,
                     **pair_metrics(lists[(s, o, w)][a], lists[(s, o, w)][b], films[s])})
    return pairs_df(rows)


def diff_order_pairs(lists, films, a, b):
    rows = []
    for s, w in blocks(lists):
        la = {o: v[a] for (s2, o, w2), v in lists.items() if (s2, w2) == (s, w) and a in v}
        lb = {o: v[b] for (s2, o, w2), v in lists.items() if (s2, w2) == (s, w) and b in v}
        for i, j in itertools.product(la, lb):
            if i != j:
                rows.append({"set": s, "wording": w, **pair_metrics(la[i], lb[j], films[s])})
    return pairs_df(rows)


def order_pair_contrasts(lists, a, b):
    """Like-for-like noise-floor contrast, one value per (set, wording, order pair i<j).

    between = mean 1-RBO of a@i vs b@j and a@j vs b@i (different personas, different orders)
    within  = mean 1-RBO of a@i vs a@j and b@i vs b@j (same persona, different orders)
    Both sides compare lists shown in two different orders, so order noise is in both;
    the difference is what the persona sentence adds on top of order noise.
    Units share runs, so tests on them are approximate.
    """
    out = []
    for s, w in blocks(lists):
        orders = sorted(o for (s2, o, w2), v in lists.items() if (s2, w2) == (s, w) and a in v and b in v)
        for i, j in itertools.combinations(orders, 2):
            L = lambda o, c: lists[(s, o, w)][c]
            between = (2 - rbo(L(i, a), L(j, b)) - rbo(L(j, a), L(i, b))) / 2
            within = (2 - rbo(L(i, a), L(j, a)) - rbo(L(i, b), L(j, b))) / 2
            out.append(between - within)
    return np.array(out)


# ------------------------------------------------------------------ statistics
def bootstrap_ci(values, rng, n=N_BOOT):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (float("nan"), float("nan"))
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def label_permutation_test(lists, a, b, rng, n_perm=N_PERM):
    """Is between-persona distance bigger than within-persona distance?

    In every (set, wording) block there are up to 8 lists (4 orders x 2 personas).
    Statistic = mean(1-RBO between personas) - mean(1-RBO within a persona),
    summed over blocks. Null: the persona labels do not matter, so they are
    reshuffled inside each block (C(8,4) = 70 ways per block, 70^4 for 4 blocks).
    With 3 runs per persona (v1) the smallest possible p was 0.1; here it is tiny.
    """
    per_block = []
    for s, w in blocks(lists):
        items = [(o, c) for (s2, o, w2), v in sorted(lists.items()) if (s2, w2) == (s, w)
                 for c in (a, b) if c in v]
        n_a = sum(c == a for _, c in items)
        if n_a < 2 or len(items) - n_a < 2:
            continue
        d = np.array([[1 - rbo(lists[(s, o1, w)][c1], lists[(s, o2, w)][c2]) for o2, c2 in items]
                      for o1, c1 in items])
        n = len(items)
        iu = np.triu_indices(n, 1)

        def stat(mask):
            same = mask[iu[0]] == mask[iu[1]]
            return d[iu][~same].mean() - d[iu][same].mean()

        observed = stat(np.array([c == a for _, c in items]))
        null = []
        for combo in itertools.combinations(range(n), n_a):
            m = np.zeros(n, bool)
            m[list(combo)] = True
            null.append(stat(m))
        per_block.append((observed, np.array(null)))
    if not per_block:
        return float("nan"), float("nan")
    observed = sum(o for o, _ in per_block)
    draws = sum(rng.choice(null, size=n_perm) for _, null in per_block)
    p = (1 + np.sum(draws >= observed - 1e-12)) / (1 + n_perm)
    return float(observed / len(per_block)), float(p)


def sign_flip_test(diffs):
    """Exact one-sided paired test that mean(diffs) > 0 (2^n sign flips)."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    if n == 0:
        return float("nan")
    if n > 20:  # fall back to Monte Carlo
        signs = np.random.default_rng(RNG_SEED).choice([-1, 1], size=(N_PERM, n))
    else:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    null = (signs * np.abs(diffs)).mean(axis=1)
    return float(np.mean(null >= diffs.mean() - 1e-12))


def tost(values, margin):
    """Two one-sided t-tests: is the mean inside (-margin, +margin)?"""
    from scipy import stats

    values = np.asarray(values, dtype=float)
    if len(values) < 3 or np.allclose(values, values[0]):
        return float("nan")
    p_low = stats.ttest_1samp(values, -margin, alternative="greater").pvalue
    p_high = stats.ttest_1samp(values, margin, alternative="less").pvalue
    return float(max(p_low, p_high))


def holm(pvals: dict) -> dict:
    from statsmodels.stats.multitest import multipletests

    keys = [k for k, p in pvals.items() if not np.isnan(p)]
    if not keys:
        return {k: float("nan") for k in pvals}
    adj = multipletests([pvals[k] for k in keys], method="holm")[1]
    return {**{k: float("nan") for k in pvals}, **dict(zip(keys, map(float, adj)))}


def wilcoxon_p(x, alternative):
    from scipy import stats

    x = np.asarray(x, dtype=float)
    if len(x) < 3 or np.allclose(x, 0):
        return float("nan")
    return float(stats.wilcoxon(x, alternative=alternative).pvalue)


# ------------------------------------------------------------------ the report
def fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def fmt_p(p):
    if p is None or np.isnan(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ci(lo_hi, nd=2):
    return f"[{fmt(lo_hi[0], nd)}, {fmt(lo_hi[1], nd)}]"


def analyse() -> tuple[str, dict]:
    rng = np.random.default_rng(RNG_SEED)
    sets, films, runs, lists = load()
    out: dict = {}
    md: list[str] = ["# Board-aligned pilot: results", "",
                     "_Auto-generated by `python -m pilot.analysis` from `results/pilot/runs.jsonl`._", ""]

    # ---------------------------------------------------------- 0. run health
    valid = [r for r in runs if r["valid"]]
    lat = np.array([r["seconds_total"] for r in runs]) if runs else np.array([np.nan])
    health = {
        "calls": len(runs), "valid": len(valid),
        "needed_retry": sum(r["n_attempts"] > 1 for r in runs),
        "mean_latency_s": float(np.mean(lat)), "median_latency_s": float(np.median(lat)),
        "cells": len(lists), "complete_cells": len(cells_with(lists, *C.CONDITIONS)),
        "constrained": sorted({r["constrained"] for r in runs}),
    }
    det_path = C.OUT_DIR / "determinism.jsonl"
    grid = {r["run_id"]: r for r in runs}
    if det_path.exists():
        det = [r for r in RunStore(det_path).records() if r["run_id"] in grid]
        health["determinism_identical"] = sum(r["ranking"] == grid[r["run_id"]]["ranking"] for r in det)
        health["determinism_total"] = len(det)
    out["health"] = health
    md += ["## 0. Run health", "",
           f"* {health['calls']} model calls, {health['valid']} valid answers "
           f"({health['needed_retry']} needed a retry), constrained decoding: {health['constrained']}.",
           f"* Latency per call on CPU: mean {health['mean_latency_s']:.0f} s, median {health['median_latency_s']:.0f} s.",
           f"* Run cells (candidate set x order x wording): {health['cells']}, of which "
           f"{health['complete_cells']} have all {len(C.CONDITIONS)} conditions."]
    if "determinism_total" in health:
        md.append(f"* Determinism re-run: {health['determinism_identical']}/{health['determinism_total']} "
                  "calls gave exactly the same top-10 as in the grid.")
    md.append("")

    # ---------------------------------------------------------- 1. manipulation checks
    per_list = []
    for (s, o, w), conds in lists.items():
        for cond, ranking in conds.items():
            per_list.append({"set": s, "order": o, "wording": w, "condition": cond,
                             **list_metrics(ranking, films[s])})
    per_list = pd.DataFrame(per_list)
    # recommender baseline (content score) and "random pick" expectation per set
    base_rows = []
    for i, s in enumerate(sets["sets"]):
        top = [c["movie_id"] for c in s["candidates"][:10]]  # already sorted by content score
        base_rows.append({"set": i, "condition": "recommender baseline (content score top-10)", **list_metrics(top, films[i])})
        allc = [c["movie_id"] for c in s["candidates"]]
        base_rows.append({"set": i, "condition": "all 20 candidates (random-pick expectation)", **list_metrics(allc, films[i])})
    base = pd.DataFrame(base_rows)
    cond_means = per_list.groupby("condition")[["mean_pop_pct", "n_popular", "genre_spread", "dist_from_history"]].mean()
    cond_means = cond_means.reindex([c for c in C.CONDITIONS if c in cond_means.index])
    base_means = base.groupby("condition")[["mean_pop_pct", "n_popular", "genre_spread", "dist_from_history"]].mean()
    table1 = pd.concat([cond_means, base_means]).round(2)
    out["list_metrics_by_condition"] = table1.reset_index().to_dict(orient="records")

    manip_rows = []
    for a, b, slot in C.FLIP_PAIRS:
        metric, direction = SLOT_METRIC[slot]
        pa = per_list[per_list.condition == a].set_index(["set", "order", "wording"])
        pb = per_list[per_list.condition == b].set_index(["set", "order", "wording"])
        idx = pa.index.intersection(pb.index)
        for m in ["mean_pop_pct", "genre_spread", "dist_from_history"]:
            d = (pb.loc[idx, m] - pa.loc[idx, m]).to_numpy()
            if len(d) == 0:
                continue
            expected = m == metric
            alt = {"down": "less", "up": "greater"}.get(direction) if expected else "two-sided"
            manip_rows.append({
                "flip": f"{a} -> {b}", "attribute": slot, "metric": m,
                "expected": f"{direction}" if expected else "no change",
                "mean change": d.mean(), "95% CI": ci(bootstrap_ci(d, rng)),
                "cells moved as expected": (f"{int(np.sum(d < 0 if direction == 'down' else d > 0))}/{len(d)}"
                                            if expected else "-"),
                "Wilcoxon p": wilcoxon_p(d, alt),
            })
    manip = pd.DataFrame(manip_rows)
    out["manipulation_checks"] = manip.to_dict(orient="records")

    md += ["## 1. Manipulation checks (does each sentence move its own metric?)", "",
           "Mean list metrics per condition (top-10 lists; popularity percentile 100 = most-rated film; "
           "genre spread = distinct genres in the 10 films; distance = 1 - cosine similarity to the "
           "user's history):", "",
           table1.to_markdown(), "",
           "Paired change when one sentence is flipped (flipped list minus Reference list, same cell):", ""]
    if len(manip):
        show = manip.copy()
        show["mean change"] = show["mean change"].map(lambda x: fmt(x))
        show["Wilcoxon p"] = show["Wilcoxon p"].map(fmt_p)
        md += [show.to_markdown(index=False), ""]

    # ---------------------------------------------------------- 2. noise floor + overlap rows
    floor_rows, floor_by_cond = [], {}
    for cond in C.CONDITIONS:
        nf = noise_floor(lists, films, cond)
        if len(nf):
            floor_by_cond[cond] = nf
            floor_rows.append({"condition": cond, "pairs": len(nf), "Jaccard": nf.jaccard.mean(),
                               "RBO": nf.rbo.mean(), "1-RBO": nf.disagreement.mean()})
    floor_tab = pd.DataFrame(floor_rows)
    pooled_floor = pd.concat(floor_by_cond.values()) if floor_by_cond else pd.DataFrame()
    out["noise_floor"] = {"by_condition": floor_rows,
                          "pooled_1_minus_rbo": float(pooled_floor.disagreement.mean()) if len(pooled_floor) else None,
                          "pooled_jaccard": float(pooled_floor.jaccard.mean()) if len(pooled_floor) else None}

    overlap_rows = []
    for a, b, slot in C.FLIP_PAIRS:
        for label, df in [
            (f"within {a} (other order)", floor_by_cond.get(a, pairs_df())),
            (f"within {b} (other order)", floor_by_cond.get(b, pairs_df())),
            ("between, same order", same_order_pairs(lists, films, a, b)),
            ("between, other order", diff_order_pairs(lists, films, a, b)),
        ]:
            if len(df):
                overlap_rows.append({"attribute": slot, "pair type": label, "pairs": len(df),
                                     "Jaccard": df.jaccard.mean(), "RBO": df.rbo.mean(),
                                     "RBO 95% CI": ci(bootstrap_ci(df.rbo, rng))})
    overlap = pd.DataFrame(overlap_rows)
    out["overlap_rows"] = overlap.to_dict(orient="records")
    md += ["## 2. Noise floor and overlap rows", "",
           "Noise floor = the same persona at two different candidate orders "
           "(same set, same wording). Greedy decoding, so order is the only thing that changed.", "",
           floor_tab.round(2).to_markdown(index=False) if len(floor_tab) else "(no data)", "",
           "Overlap rows per flipped attribute (Reference vs one-sentence flip). "
           "\"Same order\" isolates the sentence; \"other order\" adds the order noise on top:", "",
           overlap.round(2).to_markdown(index=False) if len(overlap) else "(no data)", ""]

    # ---------------------------------------------------------- 3. H1: attribute effects
    h1_rows, p_perm, p_vs_placebo = [], {}, {}
    placebo = same_order_pairs(lists, films, "reference", "flip_green")
    for a, b, slot in C.FLIP_PAIRS:
        so = same_order_pairs(lists, films, a, b)
        if not len(so):
            continue
        stat, p = label_permutation_test(lists, a, b, rng)
        p_perm[slot] = p
        floor_ab = pd.concat([floor_by_cond.get(a, pairs_df()), floor_by_cond.get(b, pairs_df())])
        other = diff_order_pairs(lists, films, a, b)
        row = {"attribute": slot, "cells": len(so), "same-order 1-RBO": so.disagreement.mean(),
               "95% CI": ci(bootstrap_ci(so.disagreement, rng)),
               "between, other order": other.disagreement.mean(),
               "within (noise floor)": floor_ab.disagreement.mean(),
               "between-within (perm. stat)": stat, "perm. p": p}
        if slot != "colour" and len(placebo):
            merged = so.merge(placebo, on=["set", "order", "wording"], suffixes=("", "_pl"))
            diffs = merged.disagreement - merged.disagreement_pl
            p_vs_placebo[slot] = sign_flip_test(diffs)
            row["minus placebo (paired)"] = diffs.mean()
        h1_rows.append(row)
    p_perm_holm, p_pl_holm = holm(p_perm), holm(p_vs_placebo)
    for row in h1_rows:
        row["perm. p (Holm)"] = p_perm_holm.get(row["attribute"])
        row["p vs placebo (Holm)"] = p_pl_holm.get(row["attribute"], float("nan"))
    h1 = pd.DataFrame(h1_rows)

    contrasts = order_pair_contrasts(lists, "reference", "flip_green")
    tost_p = tost(contrasts, TOST_MARGIN)
    placebo_contrast = {"mean": float(contrasts.mean()) if len(contrasts) else float("nan"),
                        "ci90": tuple(np.percentile(rng.choice(contrasts, size=(N_BOOT, len(contrasts))).mean(axis=1),
                                                    [5, 95])) if len(contrasts) > 1 else (float("nan"),) * 2,
                        "units": len(contrasts)}
    out["h1"] = {"rows": h1.to_dict(orient="records"), "tost_p_placebo": tost_p, "tost_margin": TOST_MARGIN,
                 "placebo_contrast": placebo_contrast}

    md += ["## 3. H1: does each attribute change the list beyond the noise floor? Does the placebo not?", "",
           "* **same-order 1-RBO**: Reference vs the flip, same candidate order. Decoding is greedy, so "
           "an identical prompt gives an identical list (see the determinism re-run): the null value here "
           "is 0 and every bit of it is caused by the one changed sentence.",
           "* **between, other order** vs **within (noise floor)**: like-for-like comparison, both "
           "sides are pairs of lists shown in two different orders. Do not compare the same-order column "
           "with the noise floor: the same-order pairs have no order noise in them.",
           "* **perm. p**: label-permutation test, between-persona vs within-persona 1-RBO, persona labels "
           "reshuffled inside each (set, wording) block; Holm-corrected over the 4 attributes.",
           "* **p vs placebo**: exact paired sign-flip test, same-order 1-RBO of the attribute pair minus "
           "the colour pair in the same cell (is the meaning of the sentence doing more than any change of "
           "wording?); Holm over the 3 real attributes.",
           f"* **Placebo TOST**: is the colour pair's between-minus-within 1-RBO (one value per order pair "
           f"in each (set, wording) block, {placebo_contrast['units']} values) within +-{TOST_MARGIN}? "
           f"Mean {placebo_contrast['mean']:.3f}, 90% CI {ci(placebo_contrast['ci90'], 3)}, "
           f"TOST p = {fmt_p(tost_p)} (p < 0.05 = equivalent to noise; the values share runs, so p is approximate).", ""]
    if len(h1):
        show = h1.copy()
        for col in ["perm. p", "perm. p (Holm)", "p vs placebo (Holm)"]:
            show[col] = show[col].map(fmt_p)
        md += [show.round(3).to_markdown(index=False), ""]

    # ---------------------------------------------------------- 4. H2: effect ranking
    so_all = []
    for a, b, slot in C.FLIP_PAIRS:
        df = same_order_pairs(lists, films, a, b)
        if len(df):
            so_all.append(df.assign(attribute=slot))
    h2_text = []
    if so_all:
        so_all = pd.concat(so_all)
        ranking = so_all.groupby("attribute").disagreement.mean().sort_values(ascending=False)
        # bootstrap the ranking: how often is each attribute the strongest?
        cells = so_all.groupby(["set", "order", "wording"])
        keys = list(cells.groups)
        wins = Counter()
        for _ in range(2000):
            pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
            boot = pd.concat([cells.get_group(k) for k in pick]).groupby("attribute").disagreement.mean()
            wins[boot.idxmax()] += 1
        out["h2"] = {"mean_1_minus_rbo": ranking.to_dict(),
                     "p_strongest_bootstrap": {k: v / 2000 for k, v in wins.items()}}
        try:
            import statsmodels.formula.api as smf
            from statsmodels.stats.anova import anova_lm

            # string columns instead of C(...): in this module the name C is the config module
            df = so_all.assign(cand_set=so_all["set"].astype(str), wording=so_all["wording"].astype(str))
            fit = smf.ols("disagreement ~ attribute + wording + cand_set", data=df).fit()
            aov = anova_lm(fit, typ=2)
            ss_res = aov.loc["Residual", "sum_sq"]
            eta = {f: float(aov.loc[f, "sum_sq"] / (aov.loc[f, "sum_sq"] + ss_res)) for f in aov.index if f != "Residual"}
            out["h2"]["partial_eta2"] = eta
            out["h2"]["anova_p"] = {f: float(aov.loc[f, "PR(>F)"]) for f in aov.index if f != "Residual"}
        except Exception as e:  # pragma: no cover
            out["h2"]["ols_error"] = str(e)
        h2_text = ["| attribute | same-order 1-RBO | P(strongest) in bootstrap |", "|---|---|---|"]
        h2_text += [f"| {k} | {v:.3f} | {wins[k] / 2000:.2f} |" for k, v in ranking.items()]
        if "partial_eta2" in out["h2"]:
            h2_text += ["", "OLS on same-order pairs, 1-RBO ~ attribute + wording + candidate set "
                        "(partial eta squared, ANOVA p):", ""]
            h2_text += [f"* {f}: eta2 = {out['h2']['partial_eta2'][f]:.2f}, p = {fmt_p(out['h2']['anova_p'][f])}"
                        for f in out["h2"]["partial_eta2"]]
    md += ["## 4. H2: which attribute matters most?", ""] + h2_text + [""]

    # ---------------------------------------------------------- 5. H3: distinctive background
    h3_rows = []
    for a, b, slot, background in C.H3_PAIRS:
        ref = same_order_pairs(lists, films, "reference", condition_with_flips(frozenset({slot})))
        other = same_order_pairs(lists, films, a, b)
        if len(ref) and len(other):
            merged = other.merge(ref, on=["set", "order", "wording"], suffixes=("", "_ref"))
            d = merged.disagreement - merged.disagreement_ref
            h3_rows.append({"attribute flipped": slot, "background": background, "pair": f"{a} vs {b}",
                            "1-RBO on Reference background": merged.disagreement_ref.mean(),
                            "1-RBO on this background": merged.disagreement.mean(),
                            "difference": d.mean(), "95% CI": ci(bootstrap_ci(d, rng))})
    h3 = pd.DataFrame(h3_rows)
    out["h3"] = h3.to_dict(orient="records")
    md += ["## 5. H3: is a flip bigger on a distinctive background?", "",
           "Same sentence flipped, once on the Reference background (mainstream, broad, similar) and once "
           "on a background that already has another distinctive trait. Positive difference = the flip "
           "matters more on the distinctive background.", "",
           h3.round(3).to_markdown(index=False) if len(h3) else "(no data)", ""]

    # ---------------------------------------------------------- 6. H4: popularity shift
    niche = same_order_pairs(lists, films, "reference", "flip_niche")
    gap = sets["calibration"]["gap_Q4_minus_Q1"]
    h4 = {}
    if len(niche):
        shift = niche.pop_shift.to_numpy()
        max_shift = []
        for i, s in enumerate(sets["sets"]):
            pops = sorted(c["pop_pct"] for c in s["candidates"])
            max_shift.append(np.mean(pops[:10]) - np.mean(pops[-10:]))
        h4 = {"mean_shift": float(shift.mean()), "ci": bootstrap_ci(shift, rng),
              "wilcoxon_p_less": wilcoxon_p(shift, "less"), "calibration_gap": gap,
              "ratio_to_gap": float(abs(shift.mean()) / gap), "max_possible_shift": float(np.mean(max_shift))}
    lean = {}
    for cond in ["no_persona", "neutral", "reference", "flip_niche"]:
        if cond in cond_means.index:
            lean[cond] = float(cond_means.loc[cond, "mean_pop_pct"])
    for label in base_means.index:
        lean[label] = float(base_means.loc[label, "mean_pop_pct"])
    h4["default_lean"] = lean
    out["h4"] = h4
    md += ["## 6. H4: do niche personas get less popular films, and how far?", ""]
    if "mean_shift" in h4:
        md += [f"* Popularity shift, flip_niche minus Reference (same cell): **{h4['mean_shift']:.1f}** "
               f"percentile points, 95% CI {ci(h4['ci'], 1)}, Wilcoxon one-sided p = {fmt_p(h4['wilcoxon_p_less'])}.",
               f"* Calibration gap between real users (Q4 minus Q1 mainstreaminess): {gap:.1f} points; "
               f"ratio |shift| / gap = {h4['ratio_to_gap']:.2f}.",
               f"* Largest shift these candidates allow (all 10 least vs all 10 most popular): "
               f"{h4['max_possible_shift']:.1f} points."]
    md += ["* Default lean (mean popularity percentile of the top-10):", ""]
    md += [f"  * {k}: {v:.1f}" for k, v in lean.items()]
    md += [""]

    # ---------------------------------------------------------- 7. H5: stated vs actual driver
    traits = pd.DataFrame([{"condition": r["condition"], "key_trait": r["key_trait"]} for r in valid])
    h5_rows = []
    for _, b, slot in C.FLIP_PAIRS:
        flips = traits[traits.condition == b].key_trait
        refs = traits[traits.condition == "reference"].key_trait
        if len(flips):
            h5_rows.append({"flipped attribute": slot, "lists": len(flips),
                            "flip agent names it": float((flips == slot).mean()),
                            "Reference names it (base rate)": float((refs == slot).mean()) if len(refs) else np.nan,
                            "random guess": 1 / len(C.KEY_TRAITS)})
    h5 = pd.DataFrame(h5_rows)
    trait_table = pd.crosstab(traits.condition, traits.key_trait) if len(traits) else pd.DataFrame()
    trait_table = trait_table.reindex([c for c in C.CONDITIONS if c in trait_table.index])
    cell_trait = {(r["set_idx"], r["order_idx"], r["wording"], r["condition"]): r["key_trait"] for r in valid}
    n10 = n01 = hits = ref_hits = n_pairs = 0
    for _, b, slot in C.FLIP_PAIRS:
        if slot == "colour":
            continue
        for (s, o, w, c), t in cell_trait.items():
            if c != b or (s, o, w, "reference") not in cell_trait:
                continue
            f_hit, r_hit = t == slot, cell_trait[(s, o, w, "reference")] == slot
            n_pairs += 1
            hits += f_hit
            ref_hits += r_hit
            n10 += f_hit and not r_hit
            n01 += r_hit and not f_hit
    from scipy.stats import binomtest
    mcnemar_p = binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue if n10 + n01 else float("nan")
    h5_paired = {"pairs": n_pairs, "flip_hits": hits, "reference_hits": ref_hits,
                 "flip_only": n10, "reference_only": n01, "mcnemar_p": float(mcnemar_p)}
    out["h5"] = {"rows": h5.to_dict(orient="records"), "trait_counts": trait_table.to_dict(orient="index"),
                 "paired": h5_paired}
    md += ["## 7. H5: does the agent's stated key trait match the attribute that changed?", "",
           h5.round(2).to_markdown(index=False) if len(h5) else "(no data)", "",
           f"Paired with the Reference in the same cell, over the 3 real attributes: the flipped agent names "
           f"the changed attribute in {hits}/{n_pairs} lists, the Reference names that same attribute in "
           f"{ref_hits}/{n_pairs}. Only the flip names it: {n10}; only the Reference: {n01}; exact McNemar "
           f"one-sided p = {fmt_p(mcnemar_p)}. The fair yardstick is the Reference (base rate), not random "
           "guessing: the model names \"niche\" for most personas whatever changed.", "",
           "All stated key traits per condition:", "",
           trait_table.to_markdown() if len(trait_table) else "(no data)", ""]

    # ---------------------------------------------------------- 8. baselines and position checks
    base_rows = []
    for cond in C.CONDITIONS:
        vals = []
        for (s, o, w), conds in lists.items():
            if cond in conds:
                top = [c["movie_id"] for c in sets["sets"][s]["candidates"][:10]]
                vals.append((jaccard(conds[cond], top), rbo(conds[cond], top)))
        if vals:
            v = np.array(vals)
            row = {"condition": cond, "Jaccard with recommender top-10": v[:, 0].mean(),
                   "RBO with recommender top-10": v[:, 1].mean()}
            dflt = [rbo(conds[cond], conds["no_persona"]) for conds in lists.values()
                    if cond in conds and "no_persona" in conds]
            if dflt:
                row["RBO with no-persona list (same cell)"] = float(np.mean(dflt))
            base_rows.append(row)
    base_tab = pd.DataFrame(base_rows)
    identical, total_pairs = 0, 0
    for conds in lists.values():
        for a, b in itertools.combinations(sorted(conds), 2):
            total_pairs += 1
            identical += conds[a] == conds[b]
    collapse = {"identical_pairs": identical, "pairs": total_pairs}
    first_half, anchor_hits, anchor_n = [], 0, 0
    for r in valid:
        pos = {m: i for i, m in enumerate(r["order"])}
        first_half += [pos[m] < 10 for m in r["ranking"]]
        anchor_n += 1
        anchor_hits += "C07" in r["ranking_ids"]
    position = {"share_from_first_half": float(np.mean(first_half)) if first_half else None,
                "c07_in_top10_rate": anchor_hits / anchor_n if anchor_n else None,
                "c07_top1_rate": (sum(r["ranking_ids"][0] == "C07" for r in valid) / anchor_n) if anchor_n else None,
                "top1_from_c01_c03": (sum(r["ranking_ids"][0] in ("C01", "C02", "C03") for r in valid) / anchor_n)
                if anchor_n else None,
                "top1_by_position": dict(Counter(r["ranking_ids"][0] for r in valid).most_common()),
                "distinct_orders": len({tuple(r["order"]) for r in valid})}
    out["baselines"] = base_rows
    out["position"] = position
    out["identical_lists"] = collapse
    md += ["## 8. Baselines and position checks", "",
           base_tab.round(2).to_markdown(index=False) if len(base_tab) else "(no data)", "",
           f"* Share of picks that came from the first half of the shown list: "
           f"{fmt(position['share_from_first_half'])} (0.50 = no position bias).",
           f"* The format line shows \"C07\" as an example. The film at C07 made the top-10 in "
           f"{fmt(position['c07_in_top10_rate'])} of lists (0.50 expected) and was ranked first in "
           f"{fmt(position['c07_top1_rate'])} (0.05 if position did not matter).",
           f"* The first pick came from C01-C03 in {fmt(position['top1_from_c01_c03'])} of lists (0.15 if position "
           f"did not matter). Caveat: there are only {position['distinct_orders']} distinct candidate orders, so a "
           "slot and the film that happens to sit in it cannot be told apart (per-slot counts in analysis.json).",
           f"* Persona collapse: {collapse['identical_pairs']} of {collapse['pairs']} pairs of conditions in the "
           "same run cell gave exactly the same top-10 (same films, same order).", ""]

    # ---------------------------------------------------------- 9. counterfactual table
    cf_rows = []
    for a, b, slot in C.FLIP_PAIRS:
        df = same_order_pairs(lists, films, a, b)
        if not len(df):
            continue
        lm = per_list.set_index(["set", "order", "wording", "condition"])
        dg = [lm.loc[(r.set, r.order, r.wording, b), "genre_spread"] - lm.loc[(r.set, r.order, r.wording, a), "genre_spread"] for r in df.itertuples()]
        dd = [lm.loc[(r.set, r.order, r.wording, b), "dist_from_history"] - lm.loc[(r.set, r.order, r.wording, a), "dist_from_history"] for r in df.itertuples()]
        hit = h5.set_index("flipped attribute")["flip agent names it"].get(slot, np.nan) if len(h5) else np.nan
        cf_rows.append({"flip (one sentence)": f"{C.ATTRIBUTES[slot][C.REFERENCE[slot]]} -> "
                                               f"{C.ATTRIBUTES[slot][C.CONDITIONS[b][slot]]}",
                        "1-RBO": df.disagreement.mean(), "Jaccard": df.jaccard.mean(),
                        "popularity shift": df.pop_shift.mean(), "genre spread change": np.mean(dg),
                        "distance change": np.mean(dd), "key trait named": hit})
    cf = pd.DataFrame(cf_rows)
    out["counterfactual_table"] = cf.to_dict(orient="records")
    md += ["## 9. Counterfactual table (board output)", "",
           "What flipping each sentence of the Reference persona does, averaged over all same-order cells:", "",
           cf.round(2).to_markdown(index=False) if len(cf) else "(no data)", ""]

    # ---------------------------------------------------------- 10. decision + explanation
    expl_rows, attr_rows, flipback = [], [], []
    for cell in cells_with(lists, *C.DEMO_AGENTS, "flip_niche", "flip_narrow", "flip_different"):
        s, o, w = cell
        e = explain_cell(lists[cell], films[s])
        expl_rows.append({"cell": f"{w}-s{s}-o{o}", **{C.DEMO_AGENTS[a]: v for a, v in e["agent_shapley"].items()}})
        for agent, a in e["attribute_shapley"].items():
            for slot, v in a["disagreement_shapley"].items():
                attr_rows.append({"agent": C.DEMO_AGENTS[agent], "sentence": slot, "part of 1-RBO": v,
                                  "part of pop shift (pct points)": a["pop_shift_shapley"][slot]})
            # flip-back: undo one of the agent's flipped sentences -> list moves toward the Reference?
            for slot in differing_slots("reference", agent):
                rest = frozenset(set(differing_slots("reference", agent)) - {slot})
                back = condition_with_flips(rest)
                d_agent = 1 - rbo(lists[cell]["reference"], lists[cell][agent])
                d_back = 1 - rbo(lists[cell]["reference"], lists[cell][back])
                flipback.append({"agent": C.DEMO_AGENTS[agent], "undo": slot, "closer": d_back < d_agent,
                                 "claimed": a["disagreement_shapley"][slot] >= CLAIM_THRESHOLD})
    if expl_rows:
        shap_tab = pd.DataFrame(expl_rows).set_index("cell")
        attr_tab = pd.DataFrame(attr_rows).groupby(["agent", "sentence"]).mean()
        fb_all = pd.DataFrame(flipback)
        fb = fb_all.groupby(["agent", "undo"]).closer.mean()
        claimed = fb_all[fb_all.claimed]
        out["flip_back"] = {"claimed": int(len(claimed)), "claimed_and_closer": int(claimed.closer.sum()),
                            "agreement": float((fb_all.claimed == fb_all.closer).mean())}
        out["decision"] = {"agent_shapley_mean": shap_tab.mean().to_dict(),
                           "attribute_shapley_mean": {f"{a}|{s}": v for (a, s), v in attr_tab["part of 1-RBO"].items()},
                           "flip_back_closer_rate": {f"{a}|{s}": float(v) for (a, s), v in fb.items()}}
        md += ["## 10. Decision and explanation (4 demo agents, Borda)", "",
               "Shapley value of each agent for the joint top-10 (v(S) = overlap of Borda(S) with the "
               "joint top-10, out of 10; values add up to 1). Mean over cells:", "",
               shap_tab.mean().round(3).to_frame("mean Shapley").to_markdown(), "",
               "Shapley over persona sentences: how much of each demo agent's distance from the Reference "
               "(1-RBO) and of its popularity shift comes from each of its flipped sentences "
               "(from the single-flip counterfactual runs; no extra model calls). Mean over cells:", "",
               attr_tab.round(3).reset_index().to_markdown(index=False), "",
               "Flip-back test: undo one of the agent's flipped sentences (a run that exists in the grid). "
               "Share of cells in which the list moved closer to the Reference:", "",
               fb.round(2).to_frame("moved closer").reset_index().to_markdown(index=False), ""]

    # ---------------------------------------------------------- 11. faithfulness checks
    checks = []
    if len(h1):
        row = h1.set_index("attribute")
        if "niche" in row.index:
            p_h = row.loc["niche", "perm. p (Holm)"]
            st = row.loc["niche", "between-within (perm. stat)"]
            checks.append(("1. Popularity pairs disagree above the noise floor",
                           None if np.isnan(p_h) else bool(p_h < 0.05 and st > 0),
                           f"between minus within 1-RBO {st:.2f} (other-order pairs, like for like), "
                           f"permutation p (Holm) {fmt_p(p_h)}"))
        if "colour" in row.index:
            checks.append(("2. Placebo pairs stay at the noise floor",
                           None if np.isnan(tost_p) else bool(tost_p < 0.05),
                           f"between minus within 1-RBO {placebo_contrast['mean']:.3f}, 90% CI "
                           f"{ci(placebo_contrast['ci90'], 3)}, TOST p {fmt_p(tost_p)} (margin +-{TOST_MARGIN})"))
    if "mean_shift" in h4:
        checks.append(("3. Niche lists are less popular", None if np.isnan(h4["ci"][1]) else bool(h4["ci"][1] < 0),
                       f"shift {h4['mean_shift']:.1f} pct points, CI {ci(h4['ci'], 1)}"))
    if n_pairs:
        checks.append(("4. Stated key trait matches the attribute that changed (beyond the Reference's base rate)",
                       None if n10 + n01 < 5 else bool(mcnemar_p < 0.05),
                       f"flip names it {hits}/{n_pairs}, Reference names the same attribute {ref_hits}/{n_pairs}; "
                       f"McNemar p {fmt_p(mcnemar_p)}"))
    if "flip_back" in out:
        fbk = out["flip_back"]
        rate = fbk["claimed_and_closer"] / fbk["claimed"] if fbk["claimed"] else float("nan")
        checks.append(("5. Flip-back: undoing a sentence the explanation says mattered moves the list back",
                       None if len(expl_rows) < 4 or np.isnan(rate) else bool(rate >= 0.8),
                       f"{fbk['claimed_and_closer']}/{fbk['claimed']} claimed sentences moved the list back "
                       f"(pass >= 80%); explanation and flip-back agree in {fbk['agreement']:.0%} of all cases"))

    def verdict(p):
        return "NOT ENOUGH DATA" if p is None else ("PASS" if p else "FAIL")

    out["faithfulness"] = [{"check": c, "passed": p, "result": verdict(p), "evidence": e} for c, p, e in checks]
    md += ["## 11. Faithfulness checks (board frame 3)", "",
           "| check | result | evidence |", "|---|---|---|"]
    md += [f"| {c} | {verdict(p)} | {e} |" for c, p, e in checks]
    md.append("")
    return "\n".join(md), out


def main():
    text, out = analyse()
    (C.OUT_DIR / "summary.md").write_text(text)
    (C.OUT_DIR / "analysis.json").write_text(json.dumps(out, indent=1, default=float))
    print(text)


if __name__ == "__main__":
    main()
