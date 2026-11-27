# -*- coding: utf-8 -*-
"""Two-point (Le Cam) lower bound on the expected width of any 1-alpha interval.

For a fixed cell with change-set size m and change rate D = m/n, a label budget k
and level alpha, we ask how narrow ANY interval can be that covers the realized
gain Delta with probability at least 1 - alpha, using k labels drawn without
replacement from the change set.

Construction.  Take two compatible populations on the two-level support
z in {0, +1}: population A has a of the m units equal to +1, population B has
b = a + j.  Then Delta_A = D a / m, Delta_B = D b / m, so delta = D j / m.  A
sample of k units is multivariate hypergeometric; the total variation distance
between the two sampling laws is computed exactly.

Bound.  Let I(X) be any interval with P_i(Delta_i in I) >= 1 - alpha for
i = A, B, and let W be its width.  Put A_ev = {Delta_A in I} and
B_ev = {Delta_B in I}.  Since P_A(B_ev) >= P_B(B_ev) - TV >= 1 - alpha - TV,

    P_A(A_ev and B_ev) >= 1 - 2 alpha - TV,

and on that event both gains lie in I, so W >= delta.  Hence

    E[W] >= delta * max(0, 1 - 2 alpha - TV).

We maximise the right-hand side over all two-level pairs (a, b) for each cell and
budget.  Restricting the search to two-level populations keeps the bound valid; it
need not be tight.
"""

import json
import os
import sys

import numpy as np
from scipy.special import gammaln

sys.stdout.reconfigure(encoding="utf-8")

REV = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(REV))
CK = os.path.join(ROOT, "histotutor", "checkpoints")
OUT = os.path.join(REV, "results_two_point_bound.json")

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
K_GRID = [25, 50, 100, 200]
ALPHA = 0.05
MIN_M = 20
A_GRID = 24
J_CAP = 800


def logcomb_table(n_top, k_max):
    """L[a, x] = log C(a, x) for a = 0..n_top, x = 0..k_max."""
    a = np.arange(0, n_top + 1)[:, None]
    x = np.arange(0, k_max + 1)[None, :]
    L = gammaln(a + 1) - gammaln(x + 1) - gammaln(a - x + 1)
    L[~np.isfinite(L)] = -np.inf
    return L


def cells():
    out = []
    for dom in DOMAINS:
        z = np.load(os.path.join(CK, "ci_preds_%s.npz" % dom))
        y = z["y"]
        n = len(y)
        for a in MODELS:
            for b in MODELS:
                if a == b:
                    continue
                pa, pb = z["pred_" + a], z["pred_" + b]
                sw = (pa != pb) & (z["conf_" + b] > z["conf_" + a])
                m = int(sw.sum())
                if m < MIN_M:
                    continue
                out.append({"domain": dom, "a": a, "b": b, "n": int(n),
                            "m": m, "D": m / n})
    return out


def pmf_all_counts(L, m, k):
    """P[a, x] = Hypergeom(x; m, a, k) for a = 0..m, x = 0..k."""
    xs = np.arange(0, k + 1)
    # need L[a, x] and L[m-a, k-x]
    La = L[:, :k + 1]                       # (m+1, k+1)
    Lb = L[:, ::-1][:, (L.shape[1] - 1 - k):(L.shape[1])]  # placeholder
    # build L[m-a, k-x] explicitly
    idx_b = (m - np.arange(0, m + 1))[:, None]
    idx_x = (k - xs)[None, :]
    Lb = L[idx_b, idx_x]
    norm = L[m, k]
    logp = La + Lb - norm
    with np.errstate(under="ignore"):
        P = np.exp(logp)
    return P


def best_bound(cell, k, alpha, L):
    m, D = cell["m"], cell["D"]
    factor0 = 1.0 - 2.0 * alpha
    P = pmf_all_counts(L, m, k)              # (m+1, k+1)
    a_vals = sorted(set(int(round(v)) for v in np.linspace(0, max(m - 1, 0), A_GRID)))
    jmax = min(J_CAP, m)
    js = np.arange(1, jmax + 1)
    delta = D * js / m
    best = {"bound": 0.0, "tv": None, "delta": 0.0, "pop_a": None, "pop_b": None, "j": None}
    for a in a_vals:
        b_idx = np.arange(a + 1, min(a + jmax, m) + 1)
        if b_idx.size == 0:
            continue
        tv = 0.5 * np.abs(P[b_idx] - P[a][None, :]).sum(axis=1)
        jj = b_idx - a
        dl = D * jj / m
        val = dl * np.maximum(0.0, factor0 - tv)
        i = int(np.argmax(val))
        if val[i] > best["bound"]:
            best = {"bound": float(val[i]), "tv": float(tv[i]), "delta": float(dl[i]),
                    "pop_a": a, "pop_b": int(b_idx[i]), "j": int(jj[i])}
    return best


def main():
    cs = cells()
    ladder = json.load(open(os.path.join(REV, "results_ladder_cp_v2.json"), encoding="utf-8"))
    cp_mean = {int(r["k"]): float(r["mean_width"]) for r in ladder["rows"]}

    rows = []
    for c in cs:
        L = logcomb_table(c["m"], max(K_GRID))
        for k in K_GRID:
            b = best_bound(c, k, ALPHA, L)
            rows.append({
                "domain": c["domain"], "a": c["a"], "b_model": c["b"],
                "m": c["m"], "D": round(c["D"], 12), "k": k,
                "bound": b["bound"], "delta": b["delta"], "tv": b["tv"],
                "pop_a": b["pop_a"], "pop_b": b["pop_b"],
            })
        print("done", c["domain"], c["a"], "->", c["b"], "m=%d" % c["m"], flush=True)

    summary = {}
    for k in K_GRID:
        bs = np.array([r["bound"] for r in rows if r["k"] == k], dtype=float)
        summary[str(k)] = {
            "n_cells": int(bs.size),
            "mean_bound": float(bs.mean()),
            "median_bound": float(np.median(bs)),
            "min_bound": float(bs.min()),
            "max_bound": float(bs.max()),
            "n_nonzero": int((bs > 0).sum()),
            "cp_mean_width": cp_mean.get(k),
            "ratio_cp_over_mean_bound": float(cp_mean[k] / bs.mean()) if bs.mean() > 0 else None,
        }

    out = {
        "config": {"alpha": ALPHA, "k_grid": K_GRID, "min_m": MIN_M,
                   "a_grid": A_GRID, "j_cap": J_CAP,
                   "support": "two-level z in {0,+1}",
                   "formula": "E[W] >= delta * max(0, 1 - 2 alpha - TV)"},
        "cells": rows,
        "summary": summary,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("wrote", OUT)
    for k in K_GRID:
        s = summary[str(k)]
        print("k=%3d mean=%.5f median=%.5f min=%.5f max=%.5f nz=%d/%d cp_w=%.5f ratio=%.2f"
              % (k, s["mean_bound"], s["median_bound"], s["min_bound"], s["max_bound"],
                 s["n_nonzero"], s["n_cells"], s["cp_mean_width"],
                 s["ratio_cp_over_mean_bound"]))


if __name__ == "__main__":
    main()
