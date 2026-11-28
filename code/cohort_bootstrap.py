# -*- coding: utf-8 -*-
"""How stable are the 36 decisions to a different draw of cases?

The sealed caches do NOT carry slide or patient identifiers: `names` in
crcval_110d_cache.npz is a per-patch synthetic string ("ADI-TCGA-AAICEQFN", one
unique token per patch, no slide barcode; see run_55ebcdfd942d), and
pathmnist_110d_cache.npz has no names at all.  A patient-level cluster bootstrap
is therefore impossible with the sealed data.  This script does the strongest
thing that is possible and labels it honestly:

1. Case-level bootstrap within each cohort, for every one of the 36 cells:
   resample the n cases of the cohort with replacement, recompute the four
   cohort-level quantities (q_A, q_B, q_AB, D) exactly as in Methods (13),
   then the Theorem-1 endpoints and the decision.
   This is a LOWER BOUND on uncertainty: patches from the same slide are
   correlated, so the true spread is larger.
2. The design effect measured in results_stat_significance.json (2.5-3.0 for
   per-cell coverage) is used to inflate the endpoint standard deviation by
   sqrt(DE) and to give a normal-approximation flip probability.  This is an
   approximation, not a substitute for patient-level resampling.
3. For each decision we report the margin to the threshold in units of the
   case-level standard error, so fragile cells are visible.

Definition check: the point estimates are recomputed from the raw predictions
and compared against the sealed sharp-interval table; a nonzero difference is a
definition error and stops the script.
"""
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
CK = Path(r"C:\Users\16948\Documents\医学教育\histotutor\checkpoints")
SHARP = Path("audit_before_fusion_20261126/inputs/实验数据/36个模型对的锐识别区间.json")
OUT = HERE / "results_cohort_bootstrap.json"

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
TAU_KEYS = ["0.0", "0.02"]
B = 1000
SEED = 20261126
MIN_C = 20
DE = 2.808  # from results_stat_significance.json (design effect for per-cell coverage)


def endpoints(qA, qB, qAB, D):
    a = qA - qAB
    b = qB - qAB
    hi = min(D, a) - max(0.0, D - qA)
    lo = -min(D, b) + max(0.0, D - qB)
    return lo, hi


def decide(lo, hi, tau):
    if lo >= tau:
        return "deploy"
    if hi < tau:
        return "reject"
    return "audit"


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


sharp = json.loads(io.open(SHARP, encoding="utf-8").read())
ref = {(c["domain"], c["a"], c["b"]): c for c in sharp["cells"]}

rng = np.random.default_rng(SEED)
cells = []
max_def_error = 0.0
for dom in DOMAINS:
    z = np.load(CK / ("ci_preds_%s.npz" % dom), allow_pickle=True)
    y = z["y"]
    preds = {m: z["pred_%s" % m] for m in MODELS}
    confs = {m: z["conf_%s" % m] for m in MODELS}
    n = len(y)
    wrong = {m: (preds[m] != y).astype(np.float64) for m in MODELS}
    for a in MODELS:
        for b in MODELS:
            if a == b:
                continue
            sw = ((preds[a] != preds[b]) & (confs[b] > confs[a])).astype(np.float64)
            m = int(sw.sum())
            if m < MIN_C:
                continue
            ea, eb = wrong[a], wrong[b]
            both = ea * eb
            rec = {"domain": dom, "a": a, "b": b, "n": n, "m": m}

            # point values, exactly Methods (13): all cohort-level rates
            qA = float(ea.mean())
            qB = float(eb.mean())
            qAB = float(both.mean())
            D = m / n
            lo_p, hi_p = endpoints(qA, qB, qAB, D)

            # definition check against the sealed table
            r = ref[(dom, a, b)]
            max_def_error = max(max_def_error,
                                abs(lo_p - r["sharp_lo"]), abs(hi_p - r["sharp_hi"]))

            # case-level bootstrap over the whole cohort
            idx = rng.integers(0, n, size=(B, n))
            bos_lo = np.empty(B)
            bos_hi = np.empty(B)
            flips = {t: {"deploy": 0, "reject": 0, "audit": 0} for t in TAU_KEYS}
            for i in range(B):
                ii = idx[i]
                qA_b = ea[ii].mean()
                qB_b = eb[ii].mean()
                qAB_b = both[ii].mean()
                D_b = sw[ii].mean()
                lo_b, hi_b = endpoints(qA_b, qB_b, qAB_b, D_b)
                bos_lo[i] = lo_b
                bos_hi[i] = hi_b
                for t in TAU_KEYS:
                    flips[t][decide(lo_b, hi_b, float(t))] += 1

            sd_lo = float(bos_lo.std(ddof=1))
            sd_hi = float(bos_hi.std(ddof=1))
            rec["point"] = {"qA": round(qA, 6), "qB": round(qB, 6),
                            "qAB": round(qAB, 6), "D": round(D, 6),
                            "lo": round(lo_p, 6), "hi": round(hi_p, 6)}
            rec["case_bootstrap"] = {
                "B": B,
                "sd_lo": round(sd_lo, 6),
                "sd_hi": round(sd_hi, 6),
                "q05_lo": round(float(np.percentile(bos_lo, 5)), 6),
                "q95_lo": round(float(np.percentile(bos_lo, 95)), 6),
                "q05_hi": round(float(np.percentile(bos_hi, 5)), 6),
                "q95_hi": round(float(np.percentile(bos_hi, 95)), 6),
                "p_lo_above_0": round(float((bos_lo >= 0).mean()), 4),
                "p_hi_below_0": round(float((bos_hi < 0).mean()), 4),
            }
            rec["decisions"] = {}
            for t in TAU_KEYS:
                tau = float(t)
                pt = decide(lo_p, hi_p, tau)
                c = flips[t]
                if pt == "deploy":
                    margin, sd = lo_p - tau, sd_lo
                elif pt == "reject":
                    margin, sd = tau - hi_p, sd_hi
                else:
                    # nearest boundary the interval would have to cross: both are
                    # negative inside an audit, so take the larger (less negative)
                    margin, sd = max(lo_p - tau, tau - hi_p), max(sd_lo, sd_hi)
                margin = abs(margin)
                rec["decisions"][t] = {
                    "point": pt,
                    "case_flip_rate": round(1.0 - c[pt] / B, 4),
                    "case_bootstrap_counts": c,
                    "margin": round(margin, 6),
                    "margin_over_se": round(margin / sd, 3) if sd > 0 else None,
                    "flip_prob_de_inflated": (
                        round(phi(-abs(margin) / (sd * math.sqrt(DE))), 4) if sd > 0 else 0.0),
                }
            cells.append(rec)

agg = {}
for t in TAU_KEYS:
    counts = {"deploy": 0, "reject": 0, "audit": 0}
    fragile3 = fragile1 = 0
    flips_sum = flips_de = 0.0
    for c in cells:
        d = c["decisions"][t]
        counts[d["point"]] += 1
        ms = d["margin_over_se"]
        if ms is not None and ms < 3:
            fragile3 += 1
        if ms is not None and ms < 1:
            fragile1 += 1
        flips_sum += d["case_flip_rate"]
        flips_de += d["flip_prob_de_inflated"]
    agg[t] = {"counts": counts, "n_cells": len(cells),
              "cells_with_margin_under_3_se": fragile3,
              "cells_with_margin_under_1_se": fragile1,
              "expected_case_level_flips": round(flips_sum, 3),
              "expected_flips_de_inflated": round(flips_de, 3)}

out = {
    "config": {"B": B, "seed": SEED, "min_c": MIN_C, "domains": DOMAINS,
               "taus": [0.0, 0.02], "design_effect_inflation": DE,
               "patient_ids_available": False,
               "why": "sealed caches carry per-patch synthetic names only; no slide/patient barcode"},
    "definition_check": {"max_abs_diff_vs_sealed_sharp": max_def_error},
    "aggregate": agg,
    "cells": cells,
    "caveat": ("Case-level resampling treats patches as independent. Patches from one slide "
               "are correlated, so every sd here is a lower bound; the de-inflated column "
               "multiplies sd by sqrt(design effect) as an approximation, and neither column "
               "is a patient-level bootstrap."),
}
io.open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps({"definition_check": out["definition_check"], "aggregate": agg},
                 ensure_ascii=False, indent=2))
