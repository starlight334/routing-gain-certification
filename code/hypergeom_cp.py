# -*- coding: utf-8 -*-
"""Exact finite-population interval for the routing gain.

The main table uses a Clopper-Pearson bound built from *binomial* tails, which
treats the without-replacement sample as if it were with replacement and is
therefore conservative.  This script replaces the binomial tail with the
hypergeometric tail, i.e. inverts the sampling distribution of the two counts
under simple random sampling without replacement.  It also produces a
family-wise version (tail budget also split over the 36 cells) so that the 36
statements can be read jointly.

One pass over cells x budgets x draws feeds every accumulator: the ladder
(coverage, widths), the five thresholds (actions and error rates), and the
family-wise action split at a zero threshold.
"""
import io
import json
import os
import sys

import numpy as np
from scipy.stats import hypergeom

sys.stdout.reconfigure(encoding="utf-8")

REV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REV)

from cp_core_v2 import K_LABELS, DRAWS, SEED, MIN_C, ALPHA, load_cells

OUT = os.path.join(REV, "results_hypergeom.json")
TAUS = [0.0, 0.01, 0.02, 0.05, 0.10]


def hg_bounds_table(m, k, tail):
    """Exact bounds on the population count K, indexed by the sample count x.

    P(X >= x | K) increases with K and P(X <= x | K) decreases with K, so the
    accepted set is an interval: K_low is the first K whose upper tail clears
    the budget, K_high the last K whose lower tail still clears it.
    """
    Ks = np.arange(m + 1)
    lo = np.zeros(k + 1, dtype=np.int64)
    hi = np.zeros(k + 1, dtype=np.int64)
    for x in range(k + 1):
        sf = hypergeom.sf(x - 1, m, Ks, k)        # P(X >= x | K), increasing in K
        cdf = hypergeom.cdf(x, m, Ks, k)          # P(X <= x | K), decreasing in K
        ok_low = np.where(sf > tail)[0]
        ok_high = np.where(cdf > tail)[0]
        lo[x] = ok_low[0] if ok_low.size else m
        hi[x] = ok_high[-1] if ok_high.size else 0
    return lo, hi


def bounds_for(tab, ap, am, kk, D, m):
    if kk >= m:
        est = D * ((ap - am) / float(m))
        return est, est
    lo_p, hi_p = tab
    lo = D * ((lo_p[ap] - hi_p[am]) / float(m))
    hi = D * ((hi_p[ap] - lo_p[am]) / float(m))
    return lo, hi


def run():
    cells = load_cells(MIN_C)
    rng = np.random.default_rng(SEED)
    n_cells = len(cells)
    main_tail = ALPHA / 4.0
    fam_tail = (ALPHA / n_cells) / 4.0

    tabs, ftabs = {}, {}
    for c in cells:
        key = (c["domain"], c["a"], c["b"])
        for k in K_LABELS:
            kk = min(k, c["m"])
            if kk >= c["m"]:
                continue
            tabs[key + (k,)] = hg_bounds_table(c["m"], kk, main_tail)
            ftabs[key + (k,)] = hg_bounds_table(c["m"], kk, fam_tail)

    lad = {k: {"hit": 0, "tot": 0, "w": [], "cm": [], "zero": 0, "lower": 0}
           for k in K_LABELS}
    st = {t: {"deploy": 0, "reject": 0, "audit": 0, "fd": 0, "fr": 0, "tot": 0}
          for t in TAUS}
    fam = {"deploy": 0, "reject": 0, "audit": 0}

    for c in cells:
        z, D, m, delta = c["z"], c["D"], c["m"], c["delta"]
        key = (c["domain"], c["a"], c["b"])
        for k in K_LABELS:
            kk = min(k, m)
            per_cell = []
            for _ in range(DRAWS):
                if kk < m:
                    smp = rng.choice(m, size=kk, replace=False)
                else:
                    smp = np.arange(m)
                zs = z[smp]
                ap = int((zs == 1).sum())
                am = int((zs == -1).sum())

                lo, hi = bounds_for(tabs[key + (k,)] if kk < m else None,
                                    ap, am, kk, D, m)
                hit = (lo - 1e-15 <= delta <= hi + 1e-15)
                lad[k]["hit"] += int(hit)
                lad[k]["tot"] += 1
                lad[k]["lower"] += int(lo <= delta + 1e-15)
                lad[k]["w"].append(hi - lo)
                per_cell.append(hi - lo)
                if hi - lo <= 0:
                    lad[k]["zero"] += 1

                for t in TAUS:
                    a = st[t]
                    a["tot"] += 1
                    if lo >= t:
                        a["deploy"] += 1
                        if delta < t:
                            a["fd"] += 1
                    elif hi < t:
                        a["reject"] += 1
                        if delta >= t:
                            a["fr"] += 1
                    else:
                        a["audit"] += 1

                if kk >= m:
                    flo, fhi = lo, hi
                else:
                    flo, fhi = bounds_for(ftabs[key + (k,)], ap, am, kk, D, m)
                if flo >= 0.0:
                    fam["deploy"] += 1
                elif fhi < 0.0:
                    fam["reject"] += 1
                else:
                    fam["audit"] += 1
            lad[k]["cm"].append(float(np.mean(per_cell)))

    out = {"config": {"cells": n_cells, "draws": DRAWS, "seed": SEED,
                      "alpha": ALPHA, "tails": 4, "main_tail": main_tail,
                      "family_tail": fam_tail, "taus": TAUS,
                      "rule": "hypergeometric inversion, exact under SRSWOR"},
           "ladder": [], "stress": [], "family": []}
    for k in K_LABELS:
        a = lad[k]
        out["ladder"].append({
            "k": k,
            "coverage_two_sided": a["hit"] / a["tot"],
            "coverage_lower_only": a["lower"] / a["tot"],
            "mean_width": float(np.mean(a["w"])),
            "median_width": float(np.median(a["w"])),
            "median_of_cell_mean_widths": float(np.median(a["cm"])),
            "min_cell_mean_width": float(np.min(a["cm"])),
            "max_cell_mean_width": float(np.max(a["cm"])),
            "zero_width_share": a["zero"] / a["tot"],
            "n_eval": a["tot"],
        })
    for t in TAUS:
        a = st[t]
        out["stress"].append({"tau": t,
                              "deploy": a["deploy"] / a["tot"],
                              "reject": a["reject"] / a["tot"],
                              "audit": a["audit"] / a["tot"],
                              "false_deploy": a["fd"] / a["tot"],
                              "false_reject": a["fr"] / a["tot"],
                              "n_eval": a["tot"]})
    tot = sum(fam.values())
    out["family"].append({"tau": 0.0, "tail_per_side_per_cell": fam_tail,
                          "deploy": fam["deploy"] / tot,
                          "reject": fam["reject"] / tot,
                          "audit": fam["audit"] / tot,
                          "n_eval": tot})

    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
    for row in out["ladder"]:
        print("k=%3d cov=%.4f lower=%.4f w=%.5f medw=%.5f zero=%.3f"
              % (row["k"], row["coverage_two_sided"], row["coverage_lower_only"],
                 row["mean_width"], row["median_of_cell_mean_widths"],
                 row["zero_width_share"]))
    for row in out["stress"]:
        print("tau=%.2f audit=%.4f deploy=%.4f reject=%.4f fd=%.6f fr=%.6f"
              % (row["tau"], row["audit"], row["deploy"], row["reject"],
                 row["false_deploy"], row["false_reject"]))
    print("family tau=0:", json.dumps(out["family"][0], ensure_ascii=False))


if __name__ == "__main__":
    run()
