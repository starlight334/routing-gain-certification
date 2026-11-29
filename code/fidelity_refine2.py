"""Streaming version of fidelity_refine: same program, but every table is kept.

The first version could not enumerate the four largest candidate sets (17k-27k
tables in one dimension, 268k in total).  Here the per-theta pmf is evaluated as

    P_theta(r, t) = binom(u, r) binom(v, t) binom(m-u-v, k-r-t) / binom(m, k)

from a precomputed log-binomial table, and the inversion is accumulated as a
running min/max over theta chunks, so memory is O(chunk x (k+1)^2) instead of
O(|Theta| x (k+1)^2).

Same construction as before: Theta uses only margins known before any
switch-set label is read (q_A, q_B, q_AB, m, n); the true counts are used only
to evaluate.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.special import gammaln

REV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REV)

import cp_core_v2 as cp2  # noqa: E402
from lp_construct import load_cells  # noqa: E402

ALPHA = 0.05
K = 25
MAX_TABLES = 300000
CHUNK = 20000
EPS = 1e-12


def theta_sets(cell):
    n, m = cell["n"], cell["m"]
    umax = int(np.floor((cell["qA"] - cell["qAB"]) * n + 1e-9))
    vmax = int(np.floor((cell["qB"] - cell["qAB"]) * n + 1e-9))
    zmax = int(np.floor(cell["qAB"] * n + 1e-9))
    us, vs = [], []
    for u in range(0, umax + 1):
        lo_v = max(0, m - u - zmax)
        hi_v = min(vmax, m - u)
        if hi_v < lo_v:
            continue
        lo = len(us)
        us.append(np.arange(lo_v, hi_v + 1))
        vs.append(np.full(hi_v - lo_v + 1, u))
    if not us:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return np.concatenate(vs).astype(np.int64), np.concatenate(us).astype(np.int64)


def log_binom_table(N):
    """log C(n, x) for n = 0..N and x = 0..K, with -inf where x > n."""
    logfact = gammaln(np.arange(N + 2))[1:]          # log(n!) for n = 0..N
    n_idx = np.arange(N + 1)[:, None]
    x_idx = np.arange(K + 1)[None, :]
    diff = n_idx - x_idx
    safe = np.where(diff >= 0, diff, 0)
    out = logfact[n_idx] - logfact[x_idx] - logfact[safe]
    return np.where(diff >= 0, out, -np.inf)


def main():
    cells = load_cells()
    out = {"config": {"k": K, "alpha": ALPHA, "max_tables": MAX_TABLES, "chunk": CHUNK},
           "cells": [], "summary": {}}

    rs, ts = np.meshgrid(np.arange(K + 1), np.arange(K + 1), indexing="ij")
    rs, ts = rs.ravel(), ts.ravel()
    ok = rs + ts <= K
    rs, ts = rs[ok], ts[ok]
    lo_z = np.array([cp2.cp_lo(int(r), K, ALPHA / 4.0) - cp2.cp_hi(int(t), K, ALPHA / 4.0)
                     for r, t in zip(rs, ts)])
    hi_z = np.array([cp2.cp_hi(int(r), K, ALPHA / 4.0) - cp2.cp_lo(int(t), K, ALPHA / 4.0)
                     for r, t in zip(rs, ts)])
    idx_r = rs[None, :]
    idx_t = ts[None, :]
    idx_s = K - rs - ts
    idx_s = idx_s[None, :]

    rows = []
    for cell in cells:
        n, m = cell["n"], cell["m"]
        D = m / n
        us, vs = theta_sets(cell)
        T = len(us)
        if T == 0:
            continue
        if T > MAX_TABLES:
            rows.append({"domain": cell["domain"], "a": cell["a"], "b": cell["b"],
                         "m": m, "n_tables": int(T), "skipped": True})
            print(f"skip {cell['domain']} {cell['a']}->{cell['b']} T={T}", flush=True)
            continue

        logC = log_binom_table(max(m, cell["c1"], cell["c2"]) + 2)
        log_norm = logC[m, K]
        zs = m - us - vs
        assert (zs >= 0).all()
        delta = (us - vs) / n

        cp_lo = D * lo_z.copy()          # bounds of the starting rule, never mutated
        cp_hi = D * hi_z.copy()
        lo_acc = cp_lo.copy()            # bounds accumulated from the inversion
        hi_acc = cp_hi.copy()
        have = np.zeros(len(rs), dtype=bool)

        # pass 1: mis-coverage of the CP rule per theta
        e_all = np.empty(T)
        for start in range(0, T, CHUNK):
            sl = slice(start, min(start + CHUNK, T))
            uu, vv, zz = us[sl], vs[sl], zs[sl]
            logP = (logC[uu[:, None], idx_r] + logC[vv[:, None], idx_t]
                    + logC[zz[:, None], idx_s] - log_norm)
            P = np.nan_to_num(np.exp(logP), nan=0.0, posinf=0.0)
            d = delta[sl][:, None]
            inside = (d >= cp_lo[None, :] - 1e-15) & (d <= cp_hi[None, :] + 1e-15)
            e_all[sl] = (P * (~inside)).sum(axis=1)

        # pass 2: spend the remaining budget and accumulate the inversion
        budget = np.maximum(0.0, ALPHA - e_all)
        for start in range(0, T, CHUNK):
            sl = slice(start, min(start + CHUNK, T))
            uu, vv, zz = us[sl], vs[sl], zs[sl]
            logP = (logC[uu[:, None], idx_r] + logC[vv[:, None], idx_t]
                    + logC[zz[:, None], idx_s] - log_norm)
            P = np.nan_to_num(np.exp(logP), nan=0.0, posinf=0.0)
            d = delta[sl][:, None]
            inside = (d >= cp_lo[None, :] - 1e-15) & (d <= cp_hi[None, :] + 1e-15)
            rejected = ~inside
            # order accepted states by decreasing probability, spend budget greedily
            order = np.argsort(-P, axis=1)
            Pord = np.take_along_axis(P, order, axis=1)
            cum = np.cumsum(Pord, axis=1)
            acc_ord = np.take_along_axis(inside, order, axis=1)
            take = acc_ord & (cum <= budget[sl][:, None])
            rej_ord = np.take_along_axis(rejected, order, axis=1) | take
            rej = np.empty_like(rej_ord)
            np.put_along_axis(rej, order, rej_ord, axis=1)
            keep = ~rej
            for j in range(len(rs)):
                col = keep[:, j]
                if not col.any():
                    continue
                dd = delta[sl][col]
                if not have[j]:
                    lo_acc[j] = dd.min()
                    hi_acc[j] = dd.max()
                    have[j] = True
                else:
                    lo_acc[j] = min(lo_acc[j], dd.min())
                    hi_acc[j] = max(hi_acc[j], dd.max())

        ustar, vstar = cell["c1"], cell["c2"]
        delta_star = (ustar - vstar) / n
        zstar = m - ustar - vstar
        logPf = (logC[ustar, rs] + logC[vstar, ts] + logC[zstar, K - rs - ts] - log_norm)
        Pf = np.exp(logPf)
        Pf = Pf / Pf.sum()

        empty = ~have
        lo_new = np.where(empty, cp_lo, lo_acc)
        hi_new = np.where(empty, cp_hi, hi_acc)
        cover_new = float(Pf[(delta_star >= lo_new - EPS) & (delta_star <= hi_new + EPS)].sum())
        w_new = float((Pf * (hi_new - lo_new)).sum())
        w_cp = float((Pf * D * (hi_z - lo_z)).sum())
        cover_cp = float(Pf[(delta_star >= D * lo_z - EPS) & (delta_star <= D * hi_z + EPS)].sum())
        share_refined = float(Pf[~empty].sum())
        row = {"domain": cell["domain"], "a": cell["a"], "b": cell["b"], "m": m,
               "n_tables": int(T), "max_e_theta": float(e_all.max()),
               "cp_cover_true": cover_cp, "new_cover_true": cover_new,
               "cp_width": w_cp, "new_width": w_new,
               "ratio": (w_new / w_cp) if w_cp > 0 else None,
               "n_empty": int(empty.sum()), "share_refined": share_refined,
               "pf_sum_dev": float(abs(Pf.sum() - 1.0))}
        rows.append(row)
        print(f"{cell['domain']} {cell['a']}->{cell['b']} T={T} maxE={row['max_e_theta']:.4f} "
              f"cov {cover_cp:.4f}->{cover_new:.4f} w {w_cp:.5f}->{w_new:.5f} "
              f"ratio {row['ratio']:.3f}", flush=True)

    out["cells"] = rows
    done = [x for x in rows if not x.get("skipped")]
    if done:
        r = [x["ratio"] for x in done if x["ratio"]]
        out["summary"] = {
            "n_cells": len(done), "n_skipped": len(rows) - len(done),
            "max_e_theta": max(x["max_e_theta"] for x in done),
            "min_cp_cover": min(x["cp_cover_true"] for x in done),
            "min_new_cover": min(x["new_cover_true"] for x in done),
            "median_ratio": float(np.median(r)) if r else None,
            "min_ratio": float(min(r)) if r else None,
            "max_ratio": float(max(r)) if r else None,
            "n_narrower": int(sum(1 for x in done if x["ratio"] and x["ratio"] < 1.0)),
            "max_pf_sum_dev": max(x["pf_sum_dev"] for x in done),
        }
        print(out["summary"], flush=True)

    with open(os.path.join(REV, "results_fidelity2.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()


