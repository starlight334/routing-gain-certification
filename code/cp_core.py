"""Main-text interval rule: discrete-aware (Clopper-Pearson) certificate at 95%.

Two experiments, one receipt:

1. The finite-label ladder.  For every cell and every budget k, draw a simple random
   sample of the changed set, and build the interval
        mu in [ cp_lo(a_+, k, a/2) - cp_hi(a_-, k, a/2),
                cp_hi(a_+, k, a/2) - cp_lo(a_-, k, a/2) ] * D
   where a_+ / a_- count z = +1 / -1 in the sample.  Reported: coverage of the true
   Delta, mean and median width, the share of draws with zero width (expected 0: a CP
   interval is never a point), the median of per-cell mean widths, and how many cells
   end up narrower than the structural bounds L1 and L2.

2. The decision stress test.  The deployment rule consumes the lower endpoint:
        certify (deploy) if lo >= tau, reject if hi < tau, otherwise audit.
   Reported per budget and threshold: coverage, action rates, false deploy (certified
   while the truth is below tau), false reject, and regret.

Both are compared against the pre-registered 99% Wald rule already in the paper, on the
same cells and the same seed, so the only difference is the rule.

Outputs:
  revision/results_ladder_cp.json
  revision/results_stress_cp.json
"""
import json
import os
import sys

import numpy as np
from scipy.special import betaincinv

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = r"C:\Users\16948\Documents\医学教育"
CK = os.path.join(ROOT, "histotutor", "checkpoints")
REV = os.path.join(ROOT, "audit_before_fusion_20261126", "revision")
LADDER_SEALED = os.path.join(ROOT, "audit_before_fusion_20261126", "inputs",
                             "实验数据", "假设信息阶梯的宽度与覆盖.json")
OUT_LADDER = os.path.join(REV, "results_ladder_cp.json")
OUT_STRESS = os.path.join(REV, "results_stress_cp.json")

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
K_LABELS = [25, 50, 100, 200]
K_GRID = [25, 50, 100, 200]
DRAWS = 400
SEED = 20261028
MIN_C = 20
ALPHA = 0.05
A2 = ALPHA / 2.0


def cp_lo(a, k, alpha):
    if a <= 0:
        return 0.0
    return float(betaincinv(a, k - a + 1, alpha))


def cp_hi(a, k, alpha):
    if a >= k:
        return 1.0
    return float(betaincinv(a + 1, k - a, 1.0 - alpha))


def cp_interval(a_plus, a_minus, k):
    """Two-sided (Bonferroni) interval for E[z], z in {-1,0,+1}."""
    lo = cp_lo(a_plus, k, A2) - cp_hi(a_minus, k, A2)
    hi = cp_hi(a_plus, k, A2) - cp_lo(a_minus, k, A2)
    return float(lo), float(hi)


def cp_lower(a_plus, a_minus, k):
    """The endpoint the deployment rule consumes (one-sided, Bonferroni)."""
    return float(cp_lo(a_plus, k, A2) - cp_hi(a_minus, k, A2))


def load_cells(min_m):
    out = []
    for dom in DOMAINS:
        with np.load(os.path.join(CK, "ci_preds_%s.npz" % dom), allow_pickle=True) as f:
            y = np.asarray(f["y"], dtype=np.int64).ravel()
            pred = {m: np.asarray(f["pred_%s" % m], dtype=np.int64).ravel() for m in MODELS}
            conf = {m: np.asarray(f["conf_%s" % m], dtype=np.float64).ravel() for m in MODELS}
        n = len(y)
        for a in MODELS:
            for b in MODELS:
                if a == b:
                    continue
                ca = pred[a] == y
                cb = pred[b] == y
                sw = (pred[a] != pred[b]) & (conf[b] > conf[a])
                m = int(sw.sum())
                if m < min_m:
                    continue
                z = (cb.astype(np.int8) - ca.astype(np.int8))[sw].astype(np.int64)
                D = m / float(n)
                out.append({"domain": dom, "a": a, "b": b, "n": n, "m": m, "z": z,
                            "D": D, "delta": D * float(z.mean())})
    return out


def counts(smp):
    return int((smp == 1).sum()), int((smp == -1).sum())


def ladder():
    cells = load_cells(MIN_C)
    sealed = json.load(open(LADDER_SEALED, encoding="utf-8"))
    w1 = {(c["domain"], c["a"], c["b"]): c["w_L1"] for c in sealed["cells"]}
    w2 = {(c["domain"], c["a"], c["b"]): c["w_L2"] for c in sealed["cells"]}
    feas = {(c["domain"], c["a"], c["b"]): c["L2_feasible"] for c in sealed["cells"]}

    rng = np.random.default_rng(SEED)
    rows, cell_level, per_cmp, cells_out = [], {}, {}, []
    for k in K_LABELS:
        hit = tot = zero = 0
        widths, cell_means, cell_medians = [], [], []
        n_below_l1 = n_below_l2 = n_feas = 0
        per_cell = []
        for c in cells:
            z, D, m = c["z"], c["D"], c["m"]
            kk = min(k, m)
            sub_hit = 0
            sub_w = []
            for _ in range(DRAWS):
                smp = z[rng.choice(m, size=kk, replace=False)]
                ap, am = counts(smp)
                lo, hi = cp_interval(ap, am, kk)
                lo, hi = lo * D, hi * D
                ok = lo <= c["delta"] <= hi
                sub_hit += int(ok)
                if hi - lo == 0.0:
                    zero += 1
                sub_w.append(hi - lo)
                hit += int(ok)
                tot += 1
                widths.append(hi - lo)
            cm = float(np.mean(sub_w))
            cmed = float(np.median(sub_w))
            cell_means.append(cm)
            cell_medians.append(cmed)
            key = (c["domain"], c["a"], c["b"])
            if feas.get(key):
                n_feas += 1
                n_below_l2 += int(cm < w2[key])
            n_below_l1 += int(cm < w1[key])
            per_cell.append({"domain": c["domain"], "a": c["a"], "b": c["b"],
                             "m": c["m"], "D": D, "delta": c["delta"],
                             "coverage": sub_hit / float(DRAWS),
                             "mean_width": cm, "median_width": cmed,
                             "w_L1": w1[key], "w_L2": w2[key],
                             "L2_feasible": bool(feas.get(key))})
        rows.append({"k": k, "rule": "cp95",
                     "coverage": hit / float(tot),
                     "mean_width": float(np.mean(widths)),
                     "median_width": float(np.median(widths)),
                     "zero_width_share": zero / float(tot),
                     "n_eval": tot})
        cell_level["k=%d" % k] = {
            "median_of_cell_mean_widths": float(np.median(cell_means)),
            "median_of_cell_median_widths": float(np.median(cell_medians)),
            "n_cells_median_width_zero": int(sum(1 for x in cell_medians if x == 0.0)),
            "n_cells": len(cells),
            "min_cell_mean_width": float(min(cell_means)),
            "max_cell_mean_width": float(max(cell_means)),
        }
        per_cmp["k=%d" % k] = {"n_cells_with_L2": n_feas,
                               "n_realised_below_L2": n_below_l2,
                               "n_realised_below_L1": n_below_l1,
                               "n_cells": len(cells)}
        cells_out.append({"k": k, "cells": per_cell})

    out = {"config": {"n_cells": len(cells), "draws": DRAWS, "seed": SEED,
                      "k_labels": K_LABELS, "min_c": MIN_C, "alpha": ALPHA,
                      "rule": "Clopper-Pearson two-sided, Bonferroni, 95%"},
           "rows": rows, "cell_level": cell_level,
           "per_cell_comparison": per_cmp, "cells": cells_out}
    with open(OUT_LADDER, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for r in rows:
        print("k=%3d cp95 cov=%.4f meanw=%.6f medw=%.6f zero=%.3f" % (
            r["k"], r["coverage"], r["mean_width"], r["median_width"],
            r["zero_width_share"]))
        print("      below L2 %d/%d  below L1 %d/%d  median-of-cell-mean %.6f" % (
            per_cmp["k=%d" % r["k"]]["n_realised_below_L2"],
            per_cmp["k=%d" % r["k"]]["n_cells_with_L2"],
            per_cmp["k=%d" % r["k"]]["n_realised_below_L1"],
            per_cmp["k=%d" % r["k"]]["n_cells"],
            cell_level["k=%d" % r["k"]]["median_of_cell_mean_widths"]))
    print("wrote", OUT_LADDER)


def stress():
    cells = load_cells(MIN_C)
    modes = ["abs0", "abs002", "abs005", "self"]
    rng = np.random.default_rng(SEED)
    rows = []
    for k in K_GRID:
        for mode in modes:
            cov = tot = dep = rej = aud = bad_dep = bad_rej = 0
            regret = 0.0
            for c in cells:
                tau = c["delta"] if mode == "self" else {
                    "abs0": 0.0, "abs002": 0.02, "abs005": 0.05}[mode]
                z, D, m = c["z"], c["D"], c["m"]
                kk = min(k, m)
                for _ in range(DRAWS):
                    smp = z[rng.choice(m, size=kk, replace=False)]
                    ap, am = counts(smp)
                    lo = cp_lower(ap, am, kk) * D
                    hi = cp_hi(ap, kk, A2) * D - cp_lo(am, kk, A2) * D
                    tot += 1
                    if lo <= c["delta"] <= hi:
                        cov += 1
                    if lo >= tau:
                        dep += 1
                        if c["delta"] < tau:
                            bad_dep += 1
                            regret += tau - c["delta"]
                    elif hi < tau:
                        rej += 1
                        if c["delta"] >= tau:
                            bad_rej += 1
                            regret += c["delta"] - tau
                    else:
                        aud += 1
            rows.append({
                "k": k, "tau_mode": mode, "rule": "cp95",
                "coverage": cov / float(tot),
                "deploy_rate": dep / float(tot),
                "reject_rate": rej / float(tot),
                "audit_rate": aud / float(tot),
                "false_deploy_rate": bad_dep / float(tot),
                "false_reject_rate": bad_rej / float(tot),
                "mean_regret": regret / float(tot),
            })
    report = {"n_cells": len(cells), "draws_per_cell": DRAWS, "seed": SEED,
              "k_grid": K_GRID, "tau_modes": modes,
              "rule": "Clopper-Pearson one-sided lower endpoint, Bonferroni, 95%",
              "grid": rows}
    with open(OUT_STRESS, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    for r in rows:
        print("k=%4d %-7s cov=%.4f dep=%.4f rej=%.4f aud=%.4f fdep=%.6f frej=%.6f reg=%.6f" % (
            r["k"], r["tau_mode"], r["coverage"], r["deploy_rate"], r["reject_rate"],
            r["audit_rate"], r["false_deploy_rate"], r["false_reject_rate"],
            r["mean_regret"]))
    print("wrote", OUT_STRESS)


if __name__ == "__main__":
    ladder()
    stress()
