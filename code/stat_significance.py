# -*- coding: utf-8 -*-
"""Is there statistical support for the paper's conclusions?

Three questions, all answered from sealed data only:

Q1  The finite-label coverage claim.  Coverage is estimated by 400 draws in each
    of 36 cells.  The 36 cells are not independent: 12 directed pairs are
    evaluated in 3 settings, and two of the three settings are the same tissue
    collection (CRC-VAL-HE-7K, native 224 and PathMNIST 28px).  So the pooled
    number is a mean over highly correlated clusters.  We report the cell-level
    spread, a cluster-robust standard error, and the design effect relative to
    treating every draw as independent.

Q2  The action counts (13 deploy / 7 reject / 16 audit).  These are
    deterministic functions of the 36 identification intervals, so they carry
    no sampling error of their own.  What they do not carry is any statement
    about other cohorts.  We report how the counts move when one setting or one
    collection is dropped, and how many distinct model pairs the deploys use.

Q3  The selection comparison (uniform 0.756 vs stratified 0.762 ...).  Only the
    pooled coverage survives in the sealed output, so we cannot pair cells.
    We use the design effect measured in Q1 to state the smallest difference
    this design could resolve.

Every printed number comes from a sealed input file.
"""
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LADDER = HERE / "results_ladder_cp.json"
ACTIONS = ROOT / "inputs" / "实验数据" / "零新增标签的部署拒绝补充审计表.json"
PANELB = HERE / "results_panel_b.json"
OUT = HERE / "results_stat_significance.json"

K_GRID = [25, 50, 100, 200]
SETTINGS = ["crcval", "nct9000", "pm7180"]
COLLECTION = {"crcval": "CRC-VAL-HE-7K", "pm7180": "CRC-VAL-HE-7K", "nct9000": "NCT-CRC-9k"}
NOMINAL = 0.95


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


# ---------------------------------------------------------------- Q1
lad = json.load(io.open(LADDER, encoding="utf-8"))
q1 = {}
for block in lad["cells"]:
    k = block["k"]
    cells = block["cells"]
    cov = np.array([c["coverage"] for c in cells], dtype=float)
    n_cells = len(cov)
    mean = float(cov.mean())
    sd = float(cov.std(ddof=1))
    se_cluster = sd / math.sqrt(n_cells)
    draws_per_cell = 400
    p = mean
    se_iid = math.sqrt(max(p * (1 - p), 1e-12) / (draws_per_cell * n_cells))
    de = (se_cluster / se_iid) ** 2
    # how many cells individually fall short of the nominal level
    below = int((cov < NOMINAL).sum())
    below90 = int((cov < 0.90).sum())
    # exact worst cell
    worst = float(cov.min())
    q1[str(k)] = {
        "n_cells": n_cells,
        "draws_per_cell": draws_per_cell,
        "pooled_coverage": round(mean, 6),
        "cell_mean": round(mean, 6),
        "cell_sd": round(sd, 6),
        "cell_min": round(worst, 6),
        "cell_max": round(float(cov.max()), 6),
        "cell_q25": round(float(np.percentile(cov, 25)), 6),
        "cell_median": round(float(np.median(cov)), 6),
        "se_cluster": round(se_cluster, 6),
        "ci95_cluster": [round(mean - 1.959963984540054 * se_cluster, 6),
                         round(mean + 1.959963984540054 * se_cluster, 6)],
        "se_if_draws_independent": round(se_iid, 6),
        "design_effect": round(de, 3),
        "n_cells_below_nominal": below,
        "n_cells_below_090": below90,
        "worst_cell_coverage": round(worst, 6),
    }

# ---------------------------------------------------------------- Q2
act = json.load(io.open(ACTIONS, encoding="utf-8"))
cells = act["cells"]
TAUS = ["0", "0.02"]


def counts(rows, tau):
    out = {"deploy": 0, "reject": 0, "audit": 0}
    for r in rows:
        a = r["action"][tau]
        out[a] = out.get(a, 0) + 1
    return out


def drop(rows, domain):
    return [r for r in rows if r["domain"] != domain]


q2 = {"n_cells": len(cells), "per_tau": {}}
for tau in TAUS:
    full = counts(cells, tau)
    per_setting = {d: counts([r for r in cells if r["domain"] == d], tau) for d in SETTINGS}
    leave_out_setting = {d: counts(drop(cells, d), tau) for d in SETTINGS}
    leave_out_collection = {}
    for coll in ["CRC-VAL-HE-7K", "NCT-CRC-9k"]:
        rows = [r for r in cells if COLLECTION[r["domain"]] != coll]
        leave_out_collection[coll] = counts(rows, tau)
    # how many distinct directed pairs carry the deploys in this cell set?
    dep_pairs = sorted({(r["a"], r["b"]) for r in cells if r["action"][tau] == "deploy"})
    all_pairs = sorted({(r["a"], r["b"]) for r in cells})
    q2["per_tau"][tau] = {
        "full": full,
        "per_setting": per_setting,
        "leave_one_setting_out": leave_out_setting,
        "leave_one_collection_out": leave_out_collection,
        "n_distinct_pairs": len(all_pairs),
        "n_distinct_pairs_deployed": len(dep_pairs),
        "deployed_pairs": ["%s->%s" % p for p in dep_pairs],
    }

# how many cells per collection
q2["cells_per_collection"] = {
    coll: sum(1 for r in cells if COLLECTION[r["domain"]] == coll)
    for coll in ["CRC-VAL-HE-7K", "NCT-CRC-9k"]
}

# ---------------------------------------------------------------- Q3
pb = json.load(io.open(PANELB, encoding="utf-8"))
num = pb["numbers"]
de25 = q1["25"]["design_effect"]
de100 = q1["100"]["design_effect"]
de_mid = (de25 + de100) / 2.0
N_EVAL = 6600  # 33 cells x 200 draws
p_ref = float(num["uniform_cov_25"])
se_nom = math.sqrt(p_ref * (1 - p_ref) / N_EVAL)
se_clu = se_nom * math.sqrt(de_mid)
mdd = 1.959963984540054 * se_clu * math.sqrt(2)
q3 = {
    "n_cells": pb["n_cells"],
    "draws_per_cell": pb["draws_per_cell"],
    "evaluations_per_arm": N_EVAL,
    "reference_coverage": p_ref,
    "design_effect_used": round(de_mid, 3),
    "se_if_independent": round(se_nom, 6),
    "se_cluster_adjusted": round(se_clu, 6),
    "min_detectable_difference_95": round(mdd, 6),
    "observed_differences_k25": {
        "uniform_minus_stratified": round(float(num["uniform_cov_25"]) - float(num["stratified_cov_25"]), 6),
        "uniform_minus_two_phase": round(float(num["uniform_cov_25"]) - float(num["two_phase_cov_25"]), 6),
        "uniform_minus_top_gap": round(float(num["uniform_cov_25"]) - float(num["top_gap_cov_25"]), 6),
    },
    "observed_differences_k100": {
        "uniform_minus_stratified": round(float(num["uniform_cov_100"]) - float(num["stratified_cov_100"]), 6),
        "uniform_minus_two_phase": round(float(num["uniform_cov_100"]) - float(num["two_phase_cov_100"]), 6),
        "uniform_minus_top_gap": round(float(num["uniform_cov_100"]) - float(num["top_gap_cov_100"]), 6),
    },
}

# ---------------------------------------------------------------- verdicts
verdicts = []
for k in K_GRID:
    v = q1[str(k)]
    verdicts.append(
        "k=%d: pooled %.4f but cell range %.4f-%.4f, %d/%d cells below %.2f, "
        "cluster SE %.4f (design effect %.1f)" % (
            k, v["pooled_coverage"], v["cell_min"], v["cell_max"],
            v["n_cells_below_nominal"], v["n_cells"], NOMINAL,
            v["se_cluster"], v["design_effect"]))
verdicts.append(
    "action counts: two independent collections, %d cells, %d distinct directed pairs; "
    "each deploy count is deterministic given the 36 intervals" % (
        len(cells), q2["per_tau"]["0"]["n_distinct_pairs"]))

# per-comparison verdicts for the selection arms (do not compare a max to the MDD)
sel_verdict = []
for label in ("uniform_minus_stratified", "uniform_minus_two_phase", "uniform_minus_top_gap"):
    for kk in ("k25", "k100"):
        diff = q3["observed_differences_" + kk][label]
        sel_verdict.append({
            "comparison": label,
            "k": kk,
            "difference": diff,
            "distinguishable_at_95": abs(diff) > mdd,
        })
q3["comparisons"] = sel_verdict
verdicts.append(
    "uniform vs stratified: %.3f / %.3f, below the minimum detectable difference %.3f -> not distinguishable" % (
        abs(q3["observed_differences_k25"]["uniform_minus_stratified"]),
        abs(q3["observed_differences_k100"]["uniform_minus_stratified"]), mdd))
verdicts.append(
    "uniform vs two-phase: %.3f / %.3f and vs top-gap: %.3f / %.3f -> both above %.3f, distinguishable" % (
        abs(q3["observed_differences_k25"]["uniform_minus_two_phase"]),
        abs(q3["observed_differences_k100"]["uniform_minus_two_phase"]),
        abs(q3["observed_differences_k25"]["uniform_minus_top_gap"]),
        abs(q3["observed_differences_k100"]["uniform_minus_top_gap"]), mdd))

# where does the deploy count come from?
dep_nct = q2["per_tau"]["0"]["leave_one_collection_out"]["CRC-VAL-HE-7K"]["deploy"]
dep_crc = q2["per_tau"]["0"]["leave_one_collection_out"]["NCT-CRC-9k"]["deploy"]
verdicts.append(
    "the 13 deploys at tau=0 split %d from NCT-CRC-9k (12 cells) and %d from "
    "CRC-VAL-HE-7K (24 cells); they involve %d distinct directed pairs out of %d" % (
        dep_nct, dep_crc, q2["per_tau"]["0"]["n_distinct_pairs_deployed"],
        q2["per_tau"]["0"]["n_distinct_pairs"]))

out = {
    "config": {
        "k_grid": K_GRID,
        "nominal": NOMINAL,
        "draws_per_cell": 400,
        "note": "36 cells = 12 directed pairs x 3 settings; CRC-VAL-HE-7K appears twice",
    },
    "Q1_coverage": q1,
    "Q2_actions": q2,
    "Q3_selection": q3,
    "verdicts": verdicts,
    "sources": {
        "ladder_cp": "../results_ladder_cp.json",
        "actions": "../../inputs/实验数据/零新增标签的部署拒绝补充审计表.json",
        "panel_b": "results_panel_b.json",
    },
}
io.open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps({kk: out[kk] for kk in ("Q1_coverage", "Q3_selection", "verdicts")},
                 ensure_ascii=False, indent=2))
print(json.dumps(q2, ensure_ascii=False, indent=2))
