"""Corrected finite-population certificate (v2).

What changed against `cp_core.py`:

1. **Tail budget.**  The endpoint is a difference of two one-sided binomial bounds,
   `L = cp_lo(a_+) - cp_hi(a_-)`.  A two-sided statement about (L, U) therefore
   involves FOUR tail events (two arms x two endpoints).  `cp_core.py` gave each arm
   `alpha/2`, i.e. a total budget of `alpha` spread over two events, which only
   justifies a two-sided level of `1 - 2*alpha`.  Here each of the four tails gets
   `alpha/4`, so the two-sided coverage of the interval is at least `1 - alpha`.

2. **Census.**  When the budget reaches the change-set size (`k >= m`) there is
   nothing left to sample: the population mean of z is known, so the exact value of
   Delta is known and the certificate must be the point `[Delta, Delta]`.  `cp_core.py`
   returned a positive-width interval there.  The ladder is now continuous at L4.

Both allocations are run on the same draws so the cost of the correction is measured.

Outputs:
  revision/results_ladder_cp_v2.json
  revision/results_stress_cp_v2.json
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
OUT_LADDER = os.path.join(REV, "results_ladder_cp_v2.json")
OUT_STRESS = os.path.join(REV, "results_stress_cp_v2.json")

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
K_LABELS = [25, 50, 100, 200]
DRAWS = 400
SEED = 20261028
MIN_C = 20
ALPHA = 0.05
A4 = ALPHA / 4.0     # four tails: two arms x two endpoints
A2 = ALPHA / 2.0     # old allocation, kept for the cost comparison
TAUS = [0.0, 0.01, 0.02, 0.05, 0.10]


def cp_lo(a, k, alpha):
    if a <= 0:
        return 0.0
    return float(betaincinv(a, k - a + 1, alpha))


def cp_hi(a, k, alpha):
    if a >= k:
        return 1.0
    return float(betaincinv(a + 1, k - a, 1.0 - alpha))


def interval(ap, am, k, alpha):
    """Two-sided interval for the population mean of z in {-1,0,+1}."""
    lo = cp_lo(ap, k, alpha) - cp_hi(am, k, alpha)
    hi = cp_hi(ap, k, alpha) - cp_lo(am, k, alpha)
    return lo, hi


def load_cells(min_m):
    out = []
    for dom in DOMAINS:
        with np.load(os.path.join(CK, "ci_preds_%s.npz" % dom), allow_pickle=True) as f:
            y = np.asarray(f["y"], dtype=np.int64).ravel()
            pred = {m: np.asarray(f["pred_%s" % m], dtype=np.int64).ravel() for m in MODELS}
            conf = {m: np.asarray(f["conf_%s" % m], dtype=np.float64).ravel() for m in MODELS}
        n = int(y.size)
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
    rows, cell_level, per_cmp = [], {}, {}
    for k in K_LABELS:
        acc = {r: {"hit": 0, "tot": 0, "w": [], "cm": [], "cmed": [],
                   "zero": 0, "census": 0, "lower_hit": 0, "n_l2": 0, "n_l1": 0}
               for r in ("cp4", "cp2s")}
        n_feas = 0
        per_cell = {"cp4": [], "cp2s": []}
        for c in cells:
            z, D, m = c["z"], c["D"], c["m"]
            kk = min(k, m)
            census = kk >= m
            cell_acc = {r: {"hit": 0, "w": [], "zero": 0} for r in ("cp4", "cp2s")}
            for _ in range(DRAWS):
                if census:
                    smp = z
                else:
                    smp = z[rng.choice(m, size=kk, replace=False)]
                ap, am = counts(smp)
                for r, alpha in (("cp4", A4), ("cp2s", A2)):
                    if census:
                        lo = hi = c["delta"] / D
                    else:
                        lo, hi = interval(ap, am, kk, alpha)
                    lo, hi = lo * D, hi * D
                    ok = lo <= c["delta"] <= hi
                    a = acc[r]
                    a["hit"] += int(ok)
                    a["lower_hit"] += int(lo <= c["delta"])
                    a["tot"] += 1
                    a["zero"] += int(hi - lo == 0.0)
                    a["census"] += int(census)
                    a["w"].append(hi - lo)
                    cell_acc[r]["hit"] += int(ok)
                    cell_acc[r]["w"].append(hi - lo)
                    cell_acc[r]["zero"] += int(hi - lo == 0.0)
            key = (c["domain"], c["a"], c["b"])
            for r in ("cp4", "cp2s"):
                cm = float(np.mean(cell_acc[r]["w"]))
                acc[r]["cm"].append(cm)
                acc[r]["cmed"].append(float(np.median(cell_acc[r]["w"])))
                per_cell[r].append({"domain": c["domain"], "a": c["a"], "b": c["b"],
                                    "m": m, "D": D, "delta": c["delta"],
                                    "coverage": cell_acc[r]["hit"] / float(DRAWS),
                                    "mean_width": cm,
                                    "median_width": float(np.median(cell_acc[r]["w"])),
                                    "zero_width_share": cell_acc[r]["zero"] / float(DRAWS),
                                    "w_L1": w1[key], "w_L2": w2[key],
                                    "L2_feasible": bool(feas.get(key))})
                if r == "cp4":
                    n_feas += int(bool(feas.get(key)))
                    acc[r]["n_l2"] += int(bool(feas.get(key)) and cm < w2[key])
                    acc[r]["n_l1"] += int(cm < w1[key])
        for r in ("cp4", "cp2s"):
            a = acc[r]
            rows.append({"k": k, "rule": r,
                         "coverage_two_sided": a["hit"] / float(a["tot"]),
                         "coverage_lower_only": a["lower_hit"] / float(a["tot"]),
                         "mean_width": float(np.mean(a["w"])),
                         "median_width": float(np.median(a["w"])),
                         "zero_width_share": a["zero"] / float(a["tot"]),
                         "census_share": a["census"] / float(a["tot"]),
                         "n_eval": a["tot"]})
            cell_level["%s|k=%d" % (r, k)] = {
                "median_of_cell_mean_widths": float(np.median(a["cm"])),
                "median_of_cell_median_widths": float(np.median(a["cmed"])),
                "n_cells_median_width_zero": int(sum(1 for x in a["cmed"] if x == 0.0)),
                "n_cells": len(cells),
                "min_cell_mean_width": float(min(a["cm"])),
                "max_cell_mean_width": float(max(a["cm"])),
            }
            if r == "cp4":
                per_cmp["k=%d" % k] = {"n_cells_with_L2": n_feas,
                                       "n_realised_below_L2": a["n_l2"],
                                       "n_realised_below_L1": a["n_l1"],
                                       "n_cells": len(cells)}
        for r in ("cp4", "cp2s"):
            cell_level["%s|k=%d" % (r, k)]["per_cell"] = per_cell[r]

    out = {"config": {"k_labels": K_LABELS, "draws": DRAWS, "seed": SEED,
                      "min_c": MIN_C, "alpha": ALPHA,
                      "tail_budget_cp4": A4, "tail_budget_cp2s": A2,
                      "cells": len(cells),
                      "note": "cp4 = four tails at alpha/4 (two-sided level 1-alpha, "
                              "census returns the exact point). cp2s = previous two-arm "
                              "allocation (two-sided level 1-2alpha), census exact."},
           "rows": rows, "cell_level": cell_level, "per_cell_comparison": per_cmp}
    return out, cells


def stress(cells):
    rng = np.random.default_rng(SEED + 1)
    grid = []
    for k in K_LABELS:
        for tau in TAUS:
            dep = rej = aud = fdep = frej = 0
            reg = 0.0
            tot = 0
            for c in cells:
                z, D, m, delta = c["z"], c["D"], c["m"], c["delta"]
                kk = min(k, m)
                census = kk >= m
                for _ in range(DRAWS):
                    if census:
                        lo = hi = delta
                    else:
                        smp = z[rng.choice(m, size=kk, replace=False)]
                        ap, am = counts(smp)
                        l, h = interval(ap, am, kk, A4)
                        lo, hi = l * D, h * D
                    if lo >= tau:
                        dep += 1
                        if delta < tau:
                            fdep += 1
                            reg += (tau - delta)
                    elif hi < tau:
                        rej += 1
                        if delta >= tau:
                            frej += 1
                            reg += (delta - tau)
                    else:
                        aud += 1
                    tot += 1
            grid.append({"k": k, "tau": tau, "rule": "cp4",
                         "deploy_rate": dep / float(tot),
                         "reject_rate": rej / float(tot),
                         "audit_rate": aud / float(tot),
                         "false_deploy_rate": fdep / float(tot),
                         "false_reject_rate": frej / float(tot),
                         "mean_regret": reg / float(tot),
                         "n_eval": tot})
    return {"config": {"k_grid": K_LABELS, "taus": TAUS, "draws": DRAWS,
                       "seed": SEED + 1, "tail_budget": A4, "cells": len(cells)},
            "grid": grid}


def main():
    lad, cells = ladder()
    with open(OUT_LADDER, "w", encoding="utf-8") as f:
        json.dump(lad, f, indent=1)
    st = stress(cells)
    with open(OUT_STRESS, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)

    print("cells:", len(cells))
    for r in lad["rows"]:
        print("%-4s k=%-4d cov2=%.4f covlo=%.4f mw=%.5f zero=%.4f census=%.4f"
              % (r["rule"], r["k"], r["coverage_two_sided"], r["coverage_lower_only"],
                 r["mean_width"], r["zero_width_share"], r["census_share"]))
    for key in ("k=25", "k=50", "k=100", "k=200"):
        pc = lad["per_cell_comparison"][key]
        print(key, "belowL2 %d/%d belowL1 %d/%d"
              % (pc["n_realised_below_L2"], pc["n_cells_with_L2"],
                 pc["n_realised_below_L1"], pc["n_cells"]))
    for g in st["grid"]:
        if abs(g["tau"] - 0.02) < 1e-12 or g["tau"] == 0.0:
            print("tau=%.2f k=%-4d dep=%.4f rej=%.4f aud=%.4f fdep=%.6f frej=%.6f"
                  % (g["tau"], g["k"], g["deploy_rate"], g["reject_rate"],
                     g["audit_rate"], g["false_deploy_rate"], g["false_reject_rate"]))


if __name__ == "__main__":
    main()
