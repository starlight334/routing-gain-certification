"""Sharp identification interval for the gain of a fixed routing rule (v2).

Observed at the population level:
    q_A  = P(model A wrong)
    q_B  = P(model B wrong)
    q_AB = P(both wrong)
    D    = P(change), the rate at which the fixed rule overrides A with B.

Target: the gain in overall error rate from using the rule instead of always A,

    Delta = P(C and E_A) - P(C and E_B),      P(C) = D.

Because predictions differ on C, a changed case cannot have both models right.
Inside C there are only three cells:
    s10 = C and A wrong and B right
    s01 = C and A right and B wrong
    s11 = C and both wrong
with s10 + s01 + s11 = D, s10 <= a = q_A - q_AB, s01 <= b = q_B - q_AB,
s11 <= q_AB.  The outside cells then adjust and are always feasible:
    t10 = a - s10, t01 = b - s01, t11 = q_AB - s11,
    t00 = 1 - q_A - q_B + q_AB >= 0.

Projecting Delta = s10 - s01 onto this polytope gives the sharp interval.
The closed form is

    hi = min(D, a) - max(0, D - q_A)
    lo = -min(D, b) + max(0, D - q_B)

and the script checks it against a linear program for every cell, and checks
that an explicit 8-cell table attains each endpoint.
"""
import json
import os

import numpy as np
from scipy.optimize import linprog

ROOT = r"C:\Users\16948\Documents\医学教育"
CKPT = os.path.join(ROOT, "histotutor", "checkpoints")
OUT = os.path.join(ROOT, "04_theory_advance", "results_sharp_interval_v2.json")

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
MIN_C = 20
TOL = 1e-10


def load(domain):
    d = np.load(os.path.join(CKPT, "ci_preds_%s.npz" % domain),
                allow_pickle=False)
    return (np.asarray(d["y"], dtype=np.int64),
            {m: np.asarray(d["pred_" + m], dtype=np.int64) for m in MODELS},
            {m: np.asarray(d["conf_" + m], dtype=np.float64) for m in MODELS})


def lp_interval(a, b, qAB, D):
    """Exact projection of the feasible polytope via linprog."""
    A_ub = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    b_ub = [a, b, qAB]
    A_eq = [[1.0, 1.0, 1.0]]
    b_eq = [D]
    c = [-1.0, 1.0, 0.0]          # minimize -(s10-s01) -> max Delta
    hi_res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                     bounds=[(0, None)] * 3, method="highs")
    lo_res = linprog([1.0, -1.0, 0.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq,
                     b_eq=b_eq, bounds=[(0, None)] * 3, method="highs")
    if not (hi_res.success and lo_res.success):
        return None, None, hi_res.message
    return float(lo_res.fun), float(-hi_res.fun), "ok"


def construct(a, b, qA, qB, qAB, D, sign):
    """8-cell table attaining one endpoint; returns (feasible, table, Delta)."""
    if sign > 0:
        if D <= a:
            s10, s01, s11 = D, 0.0, 0.0
        elif D <= qA:
            s10, s01, s11 = a, 0.0, D - a
        else:
            s10, s01, s11 = a, D - qA, qAB
    else:
        if D <= b:
            s10, s01, s11 = 0.0, D, 0.0
        elif D <= qB:
            s10, s01, s11 = 0.0, b, D - b
        else:
            s10, s01, s11 = D - qB, b, qAB
    s00 = 0.0
    t10 = a - s10
    t01 = b - s01
    t11 = qAB - s11
    t00 = 1.0 - D - t10 - t01 - t11
    cells = [s00, s10, s01, s11, t00, t10, t01, t11]
    feasible = all(x >= -TOL for x in cells)
    # remarginalise and check against the observed table
    checks = {
        "sum": s10 + s01 + s11 - D,
        "qA": (s10 + s11 + t10 + t11) - qA,
        "qB": (s01 + s11 + t01 + t11) - qB,
        "qAB": (s11 + t11) - qAB,
        "total": sum(cells) - 1.0,
    }
    consistent = all(abs(v) <= TOL for v in checks.values())
    delta = s10 - s01
    return bool(feasible and consistent), [round(x, 12) for x in cells], \
        round(delta, 12), {k: round(v, 12) for k, v in checks.items()}


def main():
    rows = []
    for dom in DOMAINS:
        y, pred, conf = load(dom)
        n = len(y)
        for a_name in MODELS:
            for b_name in MODELS:
                if a_name == b_name:
                    continue
                ca = pred[a_name] == y
                cb = pred[b_name] == y
                disagree = pred[a_name] != pred[b_name]
                change = disagree & (conf[b_name] > conf[a_name])
                m = int(change.sum())
                if m < MIN_C:
                    continue
                qA = float((~ca).mean())
                qB = float((~cb).mean())
                qAB = float(((~ca) & (~cb)).mean())
                D = m / float(n)
                z = (cb.astype(np.int8) - ca.astype(np.int8))[change]
                delta = D * float(z.mean())
                a = qA - qAB
                b = qB - qAB

                lp_lo, lp_hi, status = lp_interval(a, b, qAB, D)
                hi = min(D, a) - max(0.0, D - qA)
                lo = -min(D, b) + max(0.0, D - qB)

                ok_hi, tab_hi, d_hi, chk_hi = construct(a, b, qA, qB, qAB, D, +1)
                ok_lo, tab_lo, d_lo, chk_lo = construct(a, b, qA, qB, qAB, D, -1)

                rows.append({
                    "domain": dom, "a": a_name, "b": b_name, "n": n, "m": m,
                    "qA": round(qA, 12), "qB": round(qB, 12),
                    "qAB": round(qAB, 12), "D": round(D, 12),
                    "A_only": round(a, 12), "B_only": round(b, 12),
                    "delta": round(delta, 12),
                    "sharp_lo": round(lo, 12), "sharp_hi": round(hi, 12),
                    "lp_lo": None if lp_lo is None else round(lp_lo, 12),
                    "lp_hi": None if lp_hi is None else round(lp_hi, 12),
                    "lp_status": status,
                    "width_sharp": round(hi - lo, 12),
                    "width_2D": round(2.0 * D, 12),
                    "width_ratio": round((hi - lo) / (2.0 * D), 12),
                    "symmetric_2D_is_sharp": bool(D <= a + TOL and D <= b + TOL),
                    "D_le_A_only": bool(D <= a + TOL),
                    "D_le_B_only": bool(D <= b + TOL),
                    "D_le_qA": bool(D <= qA + TOL),
                    "D_le_qB": bool(D <= qB + TOL),
                    "common_regime": bool(D <= qA + TOL and D <= qB + TOL),
                    "hi_attainable": ok_hi,
                    "lo_attainable": ok_lo,
                    "hi_table": tab_hi,
                    "lo_table": tab_lo,
                    "hi_construction_delta": d_hi,
                    "lo_construction_delta": d_lo,
                    "hi_construction_checks": chk_hi,
                    "lo_construction_checks": chk_lo,
                    "zero_inside": bool(lo <= 0.0 <= hi),
                    "delta_inside": bool(lo - TOL <= delta <= hi + TOL),
                    "hi_negative": bool(hi < 0.0),
                    "lo_positive": bool(lo > 0.0),
                })

    def med(key):
        return float(np.median([r[key] for r in rows]))

    def frac(key):
        return float(np.mean([1.0 if r[key] else 0.0 for r in rows]))

    summary = {
        "n_cells": len(rows),
        "median_D": med("D"),
        "median_qA": med("qA"),
        "median_qB": med("qB"),
        "median_qAB": med("qAB"),
        "median_A_only": med("A_only"),
        "median_B_only": med("B_only"),
        "median_width_sharp": med("width_sharp"),
        "median_width_2D": med("width_2D"),
        "median_width_ratio": med("width_ratio"),
        "min_width_sharp": float(min(r["width_sharp"] for r in rows)),
        "max_width_sharp": float(max(r["width_sharp"] for r in rows)),
        "n_symmetric_sharp": int(sum(1 for r in rows if r["symmetric_2D_is_sharp"])),
        "n_both_endpoints_attainable": int(sum(
            1 for r in rows if r["hi_attainable"] and r["lo_attainable"])),
        "n_common_regime": int(sum(1 for r in rows if r["common_regime"])),
        "n_D_gt_A_only": int(sum(1 for r in rows if not r["D_le_A_only"])),
        "n_D_gt_B_only": int(sum(1 for r in rows if not r["D_le_B_only"])),
        "n_zero_inside": int(sum(1 for r in rows if r["zero_inside"])),
        "frac_zero_inside": frac("zero_inside"),
        "n_hi_negative": int(sum(1 for r in rows if r["hi_negative"])),
        "n_lo_positive": int(sum(1 for r in rows if r["lo_positive"])),
        "n_delta_inside": int(sum(1 for r in rows if r["delta_inside"])),
        "n_lp_matches_closed_form": int(sum(
            1 for r in rows if r["lp_lo"] is not None
            and abs(r["lp_lo"] - r["sharp_lo"]) <= 1e-8
            and abs(r["lp_hi"] - r["sharp_hi"]) <= 1e-8)),
        "max_lp_closed_gap": float(max(
            abs(r["lp_lo"] - r["sharp_lo"]) if r["lp_lo"] is not None else 9.0
            for r in rows)),
        "hard_cap": bool(all(r["sharp_hi"] <= r["D"] + 1e-9 for r in rows)),
    }
    report = {
        "config": {"min_c": MIN_C, "models": MODELS, "domains": DOMAINS,
                   "formula": "hi=min(D,A_only)-max(0,D-qA); lo=-min(D,B_only)+max(0,D-qB)"},
        "summary": summary,
        "cells": rows,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
