# -*- coding: utf-8 -*-
"""Section 4.5: what happens when the summary counts are themselves estimated.

The paper's Theorem 1 conditions on four population counts.  In deployment the
three label-dependent ones (q_A, q_B, q_AB) come from a validation sample of n
cases, and D comes from predictions and confidences, so D needs no labels.

This script replaces "the counts are known" with a joint confidence region for
theta = (q_A, q_B, q_AB) and projects the identification interval over that
region:

    J = [ inf_{theta in C} lo(theta),  sup_{theta in C} hi(theta) ].

Projection is valid by construction: if theta_true lies in C, then J contains
the identification interval at theta_true, hence contains the true gain.  It
also sidesteps the kink in lo/hi (both carry min/max), because the extremum of a
piecewise-linear function over a convex set is attained on the boundary and no
delta-method derivative is needed.

The simulation reports coverage of J and its width relative to the interval
computed at the true counts.
"""

import io
import json
import os
import sys

import numpy as np
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8")

REV = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REV, "results_projection.json")
CFG = os.path.join(REV, "proj_region_config.json")

with io.open(CFG, encoding="utf-8") as _f:
    _cfg = json.load(_f)

ALPHA = float(_cfg["alpha"])
REPS = int(_cfg["reps"])
N_DIR = int(_cfg["n_dir"])
SEED = int(_cfg["seed"])
D_FIXED = float(_cfg["D"])
CONFIGS = _cfg["configs"]


def bounds(qA, qB, qAB, D):
    """Theorem 1 endpoints.  Returns (lo, hi) arrays."""
    a = qA - qAB
    b = qB - qAB
    hi = np.minimum(D, a) - np.maximum(0.0, D - qA)
    lo = -np.minimum(D, b) + np.maximum(0.0, D - qB)
    return lo, hi


def theta_of(t):
    """Map the four cell probabilities to (q_A, q_B, q_AB)."""
    return np.array([t[1] + t[3], t[2] + t[3], t[3]])


def cov_theta(t, n):
    """Covariance of (q_A, q_B, q_AB) under a multinomial over the four cells."""
    t = np.asarray(t, float)
    M = np.array([[0.0, 1.0, 0.0, 1.0],     # q_A
                  [0.0, 0.0, 1.0, 1.0],     # q_B
                  [0.0, 0.0, 0.0, 1.0]])    # q_AB
    S = (np.diag(t) - np.outer(t, t)) / n
    return M @ S @ M.T


def feasible(qA, qB, qAB):
    return ((qAB >= 0.0) & (qAB <= np.minimum(qA, qB)) &
            (qAB >= np.maximum(0.0, qA + qB - 1.0)) &
            (qA >= 0.0) & (qA <= 1.0) & (qB >= 0.0) & (qB <= 1.0))


def project(mu, cov, D, rng, ndir=N_DIR):
    """Extremes of lo/hi over an ellipsoidal region around mu."""
    L = np.linalg.cholesky(cov + 1e-14 * np.eye(3))
    Z = rng.standard_normal((ndir, 3))
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    scale = np.sqrt(chi2.ppf(1.0 - ALPHA, 3))
    pts = mu + (Z * scale) @ L.T
    qA, qB, qAB = pts[:, 0], pts[:, 1], pts[:, 2]
    ok = feasible(qA, qB, qAB)
    if ok.sum() < 10:
        lo, hi = bounds(*mu, D)
        return float(lo), float(hi), int(ok.sum())
    lo, hi = bounds(qA[ok], qB[ok], qAB[ok], D)
    return float(lo.min()), float(hi.max()), int(ok.sum())


def run(cfg, rng):
    t = np.asarray(cfg["t"], float)
    n = int(cfg["n"])
    mu_true = theta_of(t)
    lo_t, hi_t = bounds(*mu_true, D_FIXED)
    delta_true = 0.5 * (lo_t + hi_t)      # a compatible gain strictly inside
    cov = cov_theta(t, n)

    hits, widths, widths_known, inside = 0, [], [], 0
    for _ in range(REPS):
        counts = rng.multinomial(n, t)
        qA = (counts[1] + counts[3]) / n
        qB = (counts[2] + counts[3]) / n
        qAB = counts[3] / n
        that = np.array([qA, qB, qAB])
        lo, hi, nok = project(that, cov, D_FIXED, rng)
        if lo <= delta_true <= hi:
            hits += 1
        widths.append(hi - lo)
        lo_k, hi_k = bounds(qA, qB, qAB, D_FIXED)
        widths_known.append(hi_k - lo_k)
        # a crude membership check: is the true theta inside the region?
        d = that - mu_true
        if float(d @ np.linalg.solve(cov, d)) <= chi2.ppf(1.0 - ALPHA, 3):
            inside += 1

    return {
        "tag": cfg["tag"], "n": n, "t": list(t),
        "qA": float(mu_true[0]), "qB": float(mu_true[1]),
        "qAB": float(mu_true[2]), "D": D_FIXED,
        "lo_true": float(lo_t), "hi_true": float(hi_t),
        "delta_true": float(delta_true),
        "coverage": hits / float(REPS),
        "mean_width_projected": float(np.mean(widths)),
        "mean_width_known_counts": float(np.mean(widths_known)),
        "width_ratio": float(np.mean(widths) / np.mean(widths_known)),
        "theta_inside_region": inside / float(REPS),
        "reps": REPS,
    }


def main():
    rng = np.random.default_rng(SEED)
    rows = [run(cfg, rng) for cfg in CONFIGS]
    printed = {}
    for r in rows:
        printed[r["tag"] + "_coverage"] = "%.4f" % r["coverage"]
        printed[r["tag"] + "_width"] = "%.4f" % r["mean_width_projected"]
        printed[r["tag"] + "_known"] = "%.4f" % r["mean_width_known_counts"]
        printed[r["tag"] + "_ratio"] = "%.2f" % r["width_ratio"]
        printed[r["tag"] + "_inside"] = "%.4f" % r["theta_inside_region"]

    checks = {
        "min_coverage": min(r["coverage"] for r in rows),
        "min_theta_inside": min(r["theta_inside_region"] for r in rows),
        "max_width_ratio": max(r["width_ratio"] for r in rows),
        "min_width_ratio": min(r["width_ratio"] for r in rows),
        "alpha": ALPHA, "reps": REPS, "n_dir": N_DIR, "D": D_FIXED,
    }
    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "checks": checks, "printed": printed},
                  f, ensure_ascii=False, indent=1)

    print("config      n     cover  width    known   ratio  theta_in")
    for r in rows:
        print("%-10s %5d  %.4f %.4f  %.4f  %.2f  %.4f"
              % (r["tag"], r["n"], r["coverage"], r["mean_width_projected"],
                 r["mean_width_known_counts"], r["width_ratio"],
                 r["theta_inside_region"]))
    print("min coverage %.4f   width ratio %.2f-%.2f"
          % (checks["min_coverage"], checks["min_width_ratio"],
             checks["max_width_ratio"]))


if __name__ == "__main__":
    main()
