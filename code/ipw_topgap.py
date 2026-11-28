# -*- coding: utf-8 -*-
"""Design-weighted repair for the largest-gap sampling arm.

The largest-gap arm takes the k cases whose two models disagree most.  That is a
deterministic, non-random subset: an interval built for a simple random sample
does not cover the population gain, and the bias lives in the point estimate, so
splitting the budget cannot remove it.

What does remove it is a probability sample with known inclusion probabilities.
This script builds one: cases are drawn without replacement with probabilities
proportional to a size measure (the confidence gap), and the gain is estimated by
the Horvitz-Thompson estimator with its Poisson-approximation variance.

Two arms are compared on the same cells and budget:
  * top_gap : the k largest absolute confidence gaps, naive normal interval;
  * pps_ht  : gap-proportional sample, HT estimate and normal interval.
"""
import io
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

REV = os.path.dirname(os.path.abspath(__file__))
CK = r"C:\Users\16948\Documents\医学教育\histotutor\checkpoints"

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
MIN_M = 40
DRAWS = 200
SEED = 20261028
K_GRID = [25, 50, 100]
Z = 1.959963984540054
OUT = os.path.join(REV, "results_ipw_topgap.json")


def cells():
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
                if m < MIN_M:
                    continue
                z = (cb.astype(np.int8) - ca.astype(np.int8))[sw].astype(np.float64)
                gap = np.abs(conf[b] - conf[a])[sw]
                out.append({"domain": dom, "a": a, "b": b, "n": n, "m": m,
                            "z": z, "gap": gap, "D": m / float(n),
                            "delta": (m / float(n)) * float(z.mean())})
    return out


def pps_pi(w, k):
    """Inclusion probabilities summing to k, capped at one (water filling)."""
    w = np.asarray(w, dtype=np.float64)
    pi = np.zeros_like(w)
    open_ = np.ones(w.size, dtype=bool)
    remaining = float(k)
    for _ in range(50):
        ww = w[open_]
        if ww.size == 0 or remaining <= 0:
            break
        cand = remaining * ww / ww.sum()
        over = cand >= 1.0
        idx = np.where(open_)[0]
        if over.any():
            pi[idx[over]] = 1.0
            open_[idx[over]] = False
            remaining -= float(over.sum())
            continue
        pi[idx] = cand
        break
    return np.clip(pi, 0.0, 1.0)


def pps_sample(rng, pi, k):
    """Systematic PPS sample with the given inclusion probabilities."""
    order = rng.permutation(pi.size)
    pi_sorted = pi[order]
    cum = np.cumsum(pi_sorted)
    u = rng.random() * max(cum[-1], 1e-12)
    pts = u + np.arange(k)
    idx_in_sorted = np.searchsorted(cum, pts)
    idx_in_sorted = np.clip(idx_in_sorted, 0, pi.size - 1)
    return order[idx_in_sorted]


def run():
    cs = cells()
    rng = np.random.default_rng(SEED)
    rows = []
    for k in K_GRID:
        acc = {arm: {"hit": 0, "tot": 0, "w": []} for arm in ("top_gap", "pps_ht", "pps_hajek")}
        bias = {arm: [] for arm in ("top_gap", "pps_ht", "pps_hajek")}
        for c in cs:
            z, gap, m, D, delta = c["z"], c["gap"], c["m"], c["D"], c["delta"]
            kk = min(k, m)
            order = np.argsort(-gap)
            w = gap + 1e-9
            pi = pps_pi(w, kk)
            for _ in range(DRAWS):
                # top-gap arm: deterministic, naive normal interval on the sample mean
                smp = order[:kk]
                zs = z[smp]
                est = D * float(zs.mean())
                sd = float(zs.std(ddof=1)) if kk > 1 else 0.0
                se = D * sd / np.sqrt(kk) * np.sqrt(max(0.0, 1.0 - kk / m))
                lo, hi = est - Z * se, est + Z * se
                acc["top_gap"]["hit"] += int(lo <= delta <= hi)
                acc["top_gap"]["tot"] += 1
                acc["top_gap"]["w"].append(hi - lo)
                bias["top_gap"].append(est - delta)

                # pps arm: probability sample, Horvitz-Thompson mean and variance
                smp = pps_sample(rng, pi, kk)
                zi, pii = z[smp], pi[smp]
                ht = float(np.sum(zi / pii)) / m
                var = float(np.sum((1.0 - pii) * (zi / pii) ** 2)) / (m * m)
                se = D * np.sqrt(max(var, 0.0))
                est2 = D * ht
                lo2, hi2 = est2 - Z * se, est2 + Z * se
                acc["pps_ht"]["hit"] += int(lo2 <= delta <= hi2)
                acc["pps_ht"]["tot"] += 1
                acc["pps_ht"]["w"].append(hi2 - lo2)
                bias["pps_ht"].append(est2 - delta)

                # pps arm, Hajek form: ratio of weighted means, linearised variance
                wsum = float(np.sum(1.0 / pii))
                ybar = float(np.sum(zi / pii)) / wsum
                resid = zi - ybar
                var_h = float(np.sum((1.0 - pii) * (resid / pii) ** 2)) / (wsum * wsum)
                se_h = D * np.sqrt(max(var_h, 0.0))
                est3 = D * ybar
                lo3, hi3 = est3 - Z * se_h, est3 + Z * se_h
                acc["pps_hajek"]["hit"] += int(lo3 <= delta <= hi3)
                acc["pps_hajek"]["tot"] += 1
                acc["pps_hajek"]["w"].append(hi3 - lo3)
                bias["pps_hajek"].append(est3 - delta)
        for arm in ("top_gap", "pps_ht", "pps_hajek"):
            rows.append({"k": k, "arm": arm, "n_cells": len(cs),
                         "draws": DRAWS,
                         "coverage": acc[arm]["hit"] / acc[arm]["tot"],
                         "mean_width": float(np.mean(acc[arm]["w"])),
                         "mean_bias": float(np.mean(bias[arm])),
                         "n_eval": acc[arm]["tot"]})
    out = {"config": {"cells": len(cs), "draws": DRAWS, "seed": SEED, "k_grid": K_GRID,
                      "z": Z, "min_m": MIN_M,
                      "top_gap": "k largest absolute confidence gaps, naive normal interval",
                      "pps_ht": "gap-proportional PPS without replacement, "
                                "Horvitz-Thompson mean with Poisson variance"},
           "rows": rows}
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
    for r in rows:
        print("k=%3d %-8s cov=%.4f width=%.5f bias=%+.4f"
              % (r["k"], r["arm"], r["coverage"], r["mean_width"], r["mean_bias"]))


if __name__ == "__main__":
    run()
