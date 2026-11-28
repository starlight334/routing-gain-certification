"""Assumption-information ladder with the sharp identification interval (v2).

Levels, all computed per cell (36 ordered model pairs):

  L0  no labels at all: only D = P(change) is known  -> Delta in [-D, +D]
  L1  pairwise error table known (q_A, q_B, q_AB)     -> sharp interval
  L2  L1 plus a capability assumption Delta >= 0      -> [max(lo,0), hi]
  L3  25 labels drawn from the change set C           -> 95% normal width
  L4  every case in C labelled                        -> width 0

L0-L2 are identification intervals at the population level.  L3 is a sampling
interval around the direct estimate of Delta; it is intentionally labelled as
a different object.  The script also reports the shared-error share
q_AB / q_A and how often the 25-label width is narrower than L2.
"""
import json
import os

import numpy as np

ROOT = r"C:\Users\16948\Documents\医学教育"
CKPT = os.path.join(ROOT, "histotutor", "checkpoints")
OUT = os.path.join(ROOT, "04_theory_advance", "results_ladder_v2.json")

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
MIN_C = 20
K_LABELS = [25, 50, 100, 200]
Z95 = 1.96


def load(domain):
    d = np.load(os.path.join(CKPT, "ci_preds_%s.npz" % domain),
                allow_pickle=False)
    return (np.asarray(d["y"], dtype=np.int64),
            {m: np.asarray(d["pred_" + m], dtype=np.int64) for m in MODELS},
            {m: np.asarray(d["conf_" + m], dtype=np.float64) for m in MODELS})


def width_labels(D, sd, m, k):
    k_eff = min(k, m)
    if k_eff <= 1:
        return 0.0
    fpc = max(0.0, 1.0 - k_eff / float(m))
    se = sd / np.sqrt(k_eff) * np.sqrt(fpc)
    return float(2.0 * Z95 * D * se)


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
                change = (pred[a_name] != pred[b_name]) & (conf[b_name] > conf[a_name])
                m = int(change.sum())
                if m < MIN_C:
                    continue
                qA = float((~ca).mean())
                qB = float((~cb).mean())
                qAB = float(((~ca) & (~cb)).mean())
                D = m / float(n)
                a = qA - qAB
                b = qB - qAB
                hi = min(D, a) - max(0.0, D - qA)
                lo = -min(D, b) + max(0.0, D - qB)
                z = (cb.astype(np.int8) - ca.astype(np.int8))[change]
                sd = float(z.std(ddof=0))
                delta = D * float(z.mean())

                w_L0 = 2.0 * D
                w_L1 = hi - lo
                feasible_L2 = hi >= 0.0
                w_L2 = (hi - max(lo, 0.0)) if feasible_L2 else None
                widths_L3 = {str(k): width_labels(D, sd, m, k) for k in K_LABELS}

                rows.append({
                    "domain": dom, "a": a_name, "b": b_name, "n": n, "m": m,
                    "qA": round(qA, 12), "qB": round(qB, 12),
                    "qAB": round(qAB, 12), "D": round(D, 12),
                    "A_only": round(a, 12), "B_only": round(b, 12),
                    "sharp_lo": round(lo, 12), "sharp_hi": round(hi, 12),
                    "delta": round(delta, 12),
                    "shared_share": round(qAB / qA, 12) if qA > 0 else None,
                    "w_L0": round(w_L0, 12),
                    "w_L1": round(w_L1, 12),
                    "w_L2": None if w_L2 is None else round(w_L2, 12),
                    "L2_feasible": bool(feasible_L2),
                    "w_L3": {k: round(v, 12) for k, v in widths_L3.items()},
                    "w_L4": 0.0,
                })

    def med(key, only=None):
        vals = [r[key] for r in rows if r[key] is not None
                and (only is None or only(r))]
        return float(np.median(vals)) if vals else None

    l2_rows = [r for r in rows if r["L2_feasible"]]
    l3_25 = [r["w_L3"]["25"] for r in rows]
    l2_25 = [r["w_L2"] for r in l2_rows]
    summary = {
        "n_cells": len(rows),
        "n_L2_feasible": len(l2_rows),
        "n_L2_refuted": len(rows) - len(l2_rows),
        "median_w_L0": med("w_L0"),
        "median_w_L1": med("w_L1"),
        "median_w_L2": float(np.median(l2_25)) if l2_25 else None,
        "median_w_L3_25": float(np.median(l3_25)),
        "median_shared_share": med("shared_share"),
        "min_shared_share": float(min(r["shared_share"] for r in rows
                                      if r["shared_share"] is not None)),
        "max_shared_share": float(max(r["shared_share"] for r in rows
                                      if r["shared_share"] is not None)),
        "n_L3_25_narrower_than_L2": int(sum(
            1 for r in l2_rows if r["w_L3"]["25"] < r["w_L2"] - 1e-12)),
        "n_L3_25_narrower_than_L1": int(sum(
            1 for r in rows if r["w_L3"]["25"] < r["w_L1"] - 1e-12)),
        "median_ratio_L1_over_L0": None,
        "median_ratio_L2_over_L1": None,
        "n_L3_50_narrower_than_L2": int(sum(
            1 for r in l2_rows if r["w_L3"]["50"] < r["w_L2"] - 1e-12)),
        "n_L3_50_narrower_than_L1": int(sum(
            1 for r in rows if r["w_L3"]["50"] < r["w_L1"] - 1e-12)),
        "n_L3_100_narrower_than_L2": int(sum(
            1 for r in l2_rows if r["w_L3"]["100"] < r["w_L2"] - 1e-12)),
        "n_L3_200_narrower_than_L1": int(sum(
            1 for r in rows if r["w_L3"]["200"] < r["w_L1"] - 1e-12)),
    }
    summary["median_w_L3_50"] = float(np.median([r["w_L3"]["50"] for r in rows]))
    summary["median_w_L3_100"] = float(np.median([r["w_L3"]["100"] for r in rows]))
    summary["median_w_L3_200"] = float(np.median([r["w_L3"]["200"] for r in rows]))
    summary["median_ratio_L1_over_L0"] = float(np.median(
        [r["w_L1"] / r["w_L0"] for r in rows]))
    summary["median_ratio_L2_over_L1"] = float(np.median(
        [r["w_L2"] / r["w_L1"] for r in l2_rows]))
    summary["median_ratio_L3_25_over_L2"] = float(np.median(
        [r["w_L3"]["25"] / r["w_L2"] for r in l2_rows]))

    report = {"config": {"min_c": MIN_C, "k_labels": K_LABELS,
                         "models": MODELS, "domains": DOMAINS},
              "summary": summary, "cells": rows}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
