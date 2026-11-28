"""Realised width and coverage of the finite-label (L3) interval under one sampling
programme, so that width and coverage in Table 3 come from the same draws.

The paper's Table 3 previously paired an *oracle* width (standard deviation of z taken
over the whole switch set, `ladder_v2.py`) with coverage from a different sampling
experiment.  This script draws k labels from the switch set, builds the interval with
the sample standard deviation and the finite-population correction, and reports
coverage and width from those same draws.  Oracle widths are read from the sealed
ladder file and kept only as a reference.

Output: revision/results_ladder_realized.json
"""
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = r"C:\Users\16948\Documents\医学教育"
CK = os.path.join(ROOT, "histotutor", "checkpoints")
LADDER = os.path.join(ROOT, "audit_before_fusion_20261126", "inputs", "实验数据",
                      "假设信息阶梯的宽度与覆盖.json")
OUT = os.path.join(ROOT, "audit_before_fusion_20261126", "revision", "results_ladder_realized.json")

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
MIN_C = 20
K_LABELS = [25, 50, 100, 200]
DRAWS = 400
BOOT = 200
SEED = 20261028
Z95 = 1.96


def cells():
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
                if m < MIN_C:
                    continue
                z = (cb.astype(np.int8) - ca.astype(np.int8))[sw].astype(np.int64)
                D = m / float(n)
                qA = float((~ca).mean())
                qB = float((~cb).mean())
                qAB = float(((~ca) & (~cb)).mean())
                aa, bb = qA - qAB, qB - qAB
                hi = min(D, aa) - max(0.0, D - qA)
                lo = -min(D, bb) + max(0.0, D - qB)
                out.append({"domain": dom, "a": a, "b": b, "n": n, "m": m, "z": z,
                            "D": D, "qA": qA, "qB": qB, "qAB": qAB,
                            "delta": D * float(z.mean()), "w_L1": hi - lo,
                            "sharp_lo": lo, "sharp_hi": hi})
    return out


def realised_widths(z, m, D, k, rng):
    """One draw: sample k labels uniformly from the switch set.

    Returns (width, covered_flag, zero_width_flag) for the normal and bootstrap rules.
    """
    kk = min(k, m)
    smp = rng.choice(m, size=kk, replace=False)
    zs = z[smp]
    fpc = max(0.0, 1.0 - kk / float(m))
    mu = float(zs.mean())
    sd = float(zs.std(ddof=1)) if kk > 1 else 0.0
    h_n = Z95 * sd / np.sqrt(kk) * np.sqrt(fpc)
    idx = rng.integers(0, kk, size=(BOOT, kk))
    means = zs[idx].mean(axis=1)
    lo_q, hi_q = np.percentile(means, [2.5, 97.5])
    h_b = 0.5 * float(hi_q - lo_q) * np.sqrt(fpc)
    return (2 * h_n * D, 2 * h_b * D, mu, h_n, h_b)


def main():
    cs = cells()
    with open(LADDER, encoding="utf-8") as fh:
        lad = json.load(fh)
    lad_by = {(c["domain"], c["a"], c["b"]): c for c in lad["cells"]}
    rng = np.random.default_rng(SEED)

    rows = []
    per_cell = {}
    for k in K_LABELS:
        agg = {"normal": {"hit": 0, "tot": 0, "w": [], "zero": 0, "hit_nz": 0, "tot_nz": 0},
               "boot": {"hit": 0, "tot": 0, "w": [], "zero": 0}}
        for c in cs:
            z, m, D, delta = c["z"], c["m"], c["D"], c["delta"]
            ws_n, ws_b, hits_n, hits_b, zeros = [], [], 0, 0, 0
            for _ in range(DRAWS):
                w_n, w_b, mu, h_n, h_b = realised_widths(z, m, D, k, rng)
                cover_n = (mu - h_n) * D <= delta <= (mu + h_n) * D
                cover_b = (mu - h_b) * D <= delta <= (mu + h_b) * D
                ws_n.append(w_n)
                ws_b.append(w_b)
                hits_n += int(cover_n)
                hits_b += int(cover_b)
                if w_n == 0.0:
                    zeros += 1
                agg["normal"]["tot"] += 1
                agg["boot"]["tot"] += 1
                agg["normal"]["hit"] += int(cover_n)
                agg["boot"]["hit"] += int(cover_b)
                if w_n > 0.0:
                    agg["normal"]["hit_nz"] += int(cover_n)
                    agg["normal"]["tot_nz"] += 1
                if w_n == 0.0:
                    agg["normal"]["zero"] += 1
                if w_b == 0.0:
                    agg["boot"]["zero"] += 1
                agg["normal"]["w"].append(w_n)
                agg["boot"]["w"].append(w_b)
            key = (c["domain"], c["a"], c["b"])
            lc = lad_by.get(key, {})
            per_cell.setdefault(key, {})["k=%d" % k] = {
                "mean_width_realised": float(np.mean(ws_n)),
                "median_width_realised": float(np.median(ws_n)),
                "coverage_realised": hits_n / float(DRAWS),
                "coverage_boot_realised": hits_b / float(DRAWS),
                "zero_width_share": zeros / float(DRAWS),
                "w_L1": lc.get("w_L1", c["w_L1"]),
                "w_L2": lc.get("w_L2"),
                "L2_feasible": lc.get("L2_feasible"),
                "w_L3_oracle": (lc.get("w_L3") or {}).get(str(k)),
                "delta": c["delta"], "m": m, "D": D,
            }
        for kind in ("normal", "boot"):
            a = agg[kind]
            rows.append({
                "k": k, "rule": kind,
                "coverage": a["hit"] / float(a["tot"]),
                "n_eval": a["tot"],
                "mean_width": float(np.mean(a["w"])),
                "median_width": float(np.median(a["w"])),
                "zero_width_share": a["zero"] / float(a["tot"]),
            })
        rows[-2]["coverage_given_positive_width"] = (
            agg["normal"]["hit_nz"] / float(agg["normal"]["tot_nz"]) if agg["normal"]["tot_nz"] else None)

    # per-cell comparisons: realised L3 vs the structural intervals
    counts = {}
    cell_level = {}
    for k in K_LABELS:
        narrower_l2 = narrower_l1 = tot_l2 = 0
        cell_means, cell_meds, cell_zero = [], [], 0
        for key, rec in per_cell.items():
            r = rec["k=%d" % k]
            cell_means.append(r["mean_width_realised"])
            cell_meds.append(r["median_width_realised"])
            if r["median_width_realised"] == 0.0:
                cell_zero += 1
            if r["w_L2"] is None:
                continue
            tot_l2 += 1
            if r["mean_width_realised"] < r["w_L2"]:
                narrower_l2 += 1
            if r["mean_width_realised"] < r["w_L1"]:
                narrower_l1 += 1
        counts["k=%d" % k] = {"n_cells_with_L2": tot_l2,
                              "n_realised_below_L2": narrower_l2,
                              "n_realised_below_L1": narrower_l1}
        cell_level["k=%d" % k] = {
            "median_of_cell_mean_widths": float(np.median(cell_means)),
            "median_of_cell_median_widths": float(np.median(cell_meds)),
            "n_cells_median_width_zero": int(cell_zero),
            "n_cells": len(cell_means),
            "min_cell_mean_width": float(np.min(cell_means)),
            "max_cell_mean_width": float(np.max(cell_means)),
        }

    out = {"config": {"n_cells": len(cs), "draws": DRAWS, "boot": BOOT, "seed": SEED,
                      "k_labels": K_LABELS, "min_c": MIN_C},
           "rows": rows, "per_cell_comparison": counts, "cell_level": cell_level,
           "cells": [{"domain": d, "a": a, "b": b, **per_cell[(d, a, b)]}
                     for (d, a, b) in per_cell]}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for r in rows:
        print("k=%3d %-6s cov=%.4f width mean=%.6f median=%.6f zero=%.4f" % (
            r["k"], r["rule"], r["coverage"], r["mean_width"], r["median_width"],
            r["zero_width_share"]))
    print("per-cell:", json.dumps(counts))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
