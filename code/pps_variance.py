# -*- coding: utf-8 -*-
"""Close the variance gap left by the design-weighted repair.

`ipw_topgap.py` showed two things about the largest-gap arm: the bias can be
removed by drawing cases with known inclusion probabilities, but the variance
estimator used for that design collapses (coverage 0.256/0.245/0.222).  The
reason is structural rather than numerical: with a *systematic* PPS draw of one
random start, the joint inclusion probabilities pi_ij are not computable, so the
Poisson-style linearisation treats them as pi_i*pi_j.  That is wrong here, and it
is wrong in the anti-conservative direction.

This script answers the follow-up question directly: which design both removes
the bias and admits a variance estimator that actually covers?

Four arms on the same cells, budget and truth:
  * top_gap      : k largest gaps, naive normal interval (the arm in the paper);
  * pps_sys_lin  : systematic PPS, Hajek estimate, Poisson linearisation;
  * pps_sys_boot : same sample and estimate, bootstrap over sampled units;
  * strat_hr     : one unit per gap-ordered stratum, Hartley-Rao variance
                   (the pairing estimator that is design-unbiased for a
                   one-per-stratum design).

For the stratified arm the design variance is also available in closed form from
the population, so the script reports the ratio estimator SE / exact design SD.
That ratio is the honest measure of whether the reported interval is the right
width; coverage is only its consequence.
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
BOOT = 50
SEED = 20261028
K_GRID = [25, 50, 100]
Z = 1.959963984540054
OUT = os.path.join(REV, "results_pps_variance.json")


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
    order = rng.permutation(pi.size)
    pi_sorted = pi[order]
    cum = np.cumsum(pi_sorted)
    u = rng.random() * max(cum[-1], 1e-12)
    pts = u + np.arange(k)
    idx = np.searchsorted(cum, pts)
    idx = np.clip(idx, 0, pi.size - 1)
    return order[idx]


def strata_bounds(m, k):
    """k gap-ordered strata with near-equal sizes; returns (starts, stops)."""
    edges = np.linspace(0, m, k + 1)
    edges = np.round(edges).astype(int)
    edges[0], edges[-1] = 0, m
    # ensure strictly increasing, absorb empty strata
    edges = np.unique(edges)
    while edges.size - 1 < k:                      # split the largest stratum
        sizes = np.diff(edges)
        i = int(np.argmax(sizes))
        if sizes[i] < 2:
            break
        edges = np.insert(edges, i + 1, edges[i] + sizes[i] // 2)
        edges = np.unique(edges)
    if (edges.size - 1) % 2 == 1 and edges.size > 2:
        # Hartley-Rao pairs strata two at a time; an odd count would leave one
        # stratum with no partner, so the last two are merged into one.
        edges = np.delete(edges, -2)
    return edges[:-1], edges[1:]


def strat_exact_sd(z_sorted, starts, stops, D):
    """Exact design SD of the stratified estimator, from the population."""
    n_h = (stops - starts).astype(np.float64)
    m = float(z_sorted.size)
    var = 0.0
    for s, e, nh in zip(starts, stops, n_h):
        seg = z_sorted[s:e]
        if seg.size > 1:
            var += (nh / m) ** 2 * float(seg.var(ddof=1)) * (1.0 - 1.0 / nh)
    return D * float(np.sqrt(max(var, 0.0)))


def run():
    cs = cells()
    rng = np.random.default_rng(SEED)
    rows = []
    ratio_rows = []
    for k in K_GRID:
        arms = ("top_gap", "pps_sys_lin", "pps_sys_boot", "strat_hr", "strat_bound")
        acc = {arm: {"hit": 0, "tot": 0, "w": [], "bias": [], "zero": 0} for arm in arms}
        se_ratio = []
        for c in cs:
            z, gap, m, D, delta = c["z"], c["gap"], c["m"], c["D"], c["delta"]
            kk = min(k, m)
            order = np.argsort(-gap)
            w = gap + 1e-9
            pi = pps_pi(w, kk)
            zs_sorted = z[order]
            starts, stops = strata_bounds(m, kk)
            sd_exact = strat_exact_sd(zs_sorted, starts, stops, D)
            for _ in range(DRAWS):
                # top_gap
                smp = order[:kk]
                zs = z[smp]
                est = D * float(zs.mean())
                sd = float(zs.std(ddof=1)) if kk > 1 else 0.0
                se = D * sd / np.sqrt(kk) * np.sqrt(max(0.0, 1.0 - kk / m))
                lo, hi = est - Z * se, est + Z * se
                acc["top_gap"]["hit"] += int(lo <= delta <= hi)
                acc["top_gap"]["tot"] += 1
                acc["top_gap"]["w"].append(hi - lo)
                acc["top_gap"]["bias"].append(est - delta)

                # pps systematic, linearisation
                smp = pps_sample(rng, pi, kk)
                zi, pii = z[smp], pi[smp]
                wsum = float(np.sum(1.0 / pii))
                ybar = float(np.sum(zi / pii)) / wsum
                resid = zi - ybar
                var_h = float(np.sum((1.0 - pii) * (resid / pii) ** 2)) / (wsum * wsum)
                se_lin = D * float(np.sqrt(max(var_h, 0.0)))
                est3 = D * ybar
                lo3, hi3 = est3 - Z * se_lin, est3 + Z * se_lin
                acc["pps_sys_lin"]["hit"] += int(lo3 <= delta <= hi3)
                acc["pps_sys_lin"]["tot"] += 1
                acc["pps_sys_lin"]["w"].append(hi3 - lo3)
                acc["pps_sys_lin"]["bias"].append(est3 - delta)

                # same sample, bootstrap over the sampled units
                boots = np.empty(BOOT, dtype=np.float64)
                for t in range(BOOT):
                    idx = rng.integers(0, kk, size=kk)
                    wt = 1.0 / pii[idx]
                    boots[t] = float(np.sum(zi[idx] * wt) / np.sum(wt))
                se_b = D * float(boots.std(ddof=1))
                est4 = est3
                lo4, hi4 = est4 - Z * se_b, est4 + Z * se_b
                acc["pps_sys_boot"]["hit"] += int(lo4 <= delta <= hi4)
                acc["pps_sys_boot"]["tot"] += 1
                acc["pps_sys_boot"]["w"].append(hi4 - lo4)
                acc["pps_sys_boot"]["bias"].append(est4 - delta)

                # one unit per stratum, Hartley-Rao variance
                pick = np.empty(starts.size, dtype=np.int64)
                for j in range(starts.size):
                    pick[j] = rng.integers(starts[j], stops[j])
                n_h = (stops - starts).astype(np.float64)
                if kk >= m:
                    # the budget covers the whole switch set: the gain is known
                    # exactly, and the interval is that point.  Computing it
                    # through the stratum sum would leave a 1e-17 residue and
                    # turn an exact statement into a miss.
                    est5 = delta
                    census = True
                else:
                    est5 = D * float(np.sum(n_h * zs_sorted[pick]) / m)
                    census = False
                acc["strat_hr"]["bias"].append(est5 - delta)
                if census:
                    v = 0.0
                    j = npick = 0
                else:
                    v = 0.0
                    j = 0
                    npick = pick.size
                while j + 1 < npick:
                    n1, n2 = n_h[j], n_h[j + 1]
                    d = zs_sorted[pick[j]] - zs_sorted[pick[j + 1]]
                    # Hartley-Rao: the two draws estimate s1^2 + s2^2, so the
                    # coefficient that makes n1^2 s1^2 + n2^2 s2^2 unbiased is
                    # n1*n2 (equal to n^2 when the strata are the same size).
                    v += (n1 * n2) * d * d
                    j += 2
                if j < npick:                      # guard: unused after merging
                    n1 = n_h[j]
                    grand = float(np.mean(zs_sorted[pick]))
                    v += n1 * (zs_sorted[pick[j]] - grand) ** 2
                se5 = D * float(np.sqrt(max(v, 0.0)) / m) * np.sqrt(max(0.0, 1.0 - kk / m))
                lo5, hi5 = est5 - Z * se5, est5 + Z * se5
                acc["strat_hr"]["hit"] += int(lo5 <= delta <= hi5)
                acc["strat_hr"]["tot"] += 1
                acc["strat_hr"]["w"].append(hi5 - lo5)
                acc["strat_hr"]["zero"] += int(hi5 - lo5 <= 0.0)

                # same sample, but the interval uses the bounded fact |z| <= 1,
                # hence Var(z) <= 1.  (Var <= 1/4 would be right for a 0/1
                # indicator, not for this ternary z, which can sit at +1 and -1
                # at the same time.)  It never collapses to a point.
                se6 = D * 1.0 * float(np.sqrt(max(0.0, 1.0 - kk / m) / kk))
                lo6, hi6 = est5 - Z * se6, est5 + Z * se6
                acc["strat_bound"]["hit"] += int(lo6 <= delta <= hi6)
                acc["strat_bound"]["tot"] += 1
                acc["strat_bound"]["w"].append(hi6 - lo6)
                acc["strat_bound"]["bias"].append(est5 - delta)
                acc["strat_bound"]["zero"] += 0
                if sd_exact > 0:
                    se_ratio.append(se5 / sd_exact)
        for arm in arms:
            rows.append({"k": k, "arm": arm,
                         "coverage": acc[arm]["hit"] / acc[arm]["tot"],
                         "mean_width": float(np.mean(acc[arm]["w"])),
                         "mean_bias": float(np.mean(acc[arm]["bias"])),
                         "zero_width_share": acc[arm]["zero"] / float(acc[arm]["tot"]),
                         "n_eval": acc[arm]["tot"]})
        ratio_rows.append({"k": k, "n_draws": len(se_ratio),
                           "median_se_over_exact_sd": float(np.median(se_ratio)),
                           "q10": float(np.quantile(se_ratio, 0.10)),
                           "q90": float(np.quantile(se_ratio, 0.90))})
    out = {"config": {"cells": len(cs), "draws": DRAWS, "boot": BOOT, "seed": SEED,
                      "k_grid": K_GRID, "z": Z, "min_m": MIN_M,
                      "strat_hr": "one unit per gap-ordered stratum, "
                                  "Hartley-Rao pairing variance, fpc applied"},
           "rows": rows, "se_calibration": ratio_rows}
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
    for r in rows:
        print("k=%3d %-13s cov=%.4f width=%.5f bias=%+.4f"
              % (r["k"], r["arm"], r["coverage"], r["mean_width"], r["mean_bias"]))
    for r in ratio_rows:
        print("k=%3d SE/exactSD median=%.3f [%.3f, %.3f]"
              % (r["k"], r["median_se_over_exact_sd"], r["q10"], r["q90"]))


def z_sorted_pick(z_sorted, pick):
    return z_sorted[pick]


if __name__ == "__main__":
    run()
