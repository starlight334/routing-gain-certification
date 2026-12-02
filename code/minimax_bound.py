# -*- coding: utf-8 -*-
"""A stronger certificate than the two-point bound: the Bayes-optimal expected
width under a uniform prior over the one-sided populations, computed by a linear
program.

Model.  A cell has m change-set cases and change rate D = m/n.  Restrict to the
one-sided support z in {0, +1}: a population is indexed by u = number of +1 among
the m cases, and its gain is Delta(u) = D u / m.  A sample of k labels gives
X = number of +1 in the sample, X ~ Hypergeom(m, u, k).

A procedure chooses, for every x in 0..k, an interval I(x) of Delta values.  We
allow randomised choices, which can only lower the optimum and therefore keeps
the resulting number a valid lower bound.  Coverage must hold for every u on a
grid of populations, and we minimise the expected width under the uniform prior
on that grid.  The optimum is a lower bound on the expected width of ANY
procedure with coverage at least 1 - alpha on those populations; since those
populations are a subset of all compatible ones, it is also a lower bound for
coverage over all populations.
"""

import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from scipy.stats import hypergeom

sys.stdout.reconfigure(encoding="utf-8")

REV = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(REV))
CK = os.path.join(ROOT, "histotutor", "checkpoints")
OUT = os.path.join(REV, "results_minimax_bound.json")

ALPHA = 0.05
MIN_M = 20
GRID = 25          # number of u values on the prior / coverage grid


def load_cells():
    rows = []
    for dom in ["crcval", "nct9000", "pm7180"]:
        z = np.load(os.path.join(CK, "ci_preds_%s.npz" % dom))
        y = z["y"]
        n = len(y)
        for a in ["physics", "resnet18", "ctranspath", "phikon"]:
            for b in ["physics", "resnet18", "ctranspath", "phikon"]:
                if a == b:
                    continue
                pa, pb = z["pred_" + a], z["pred_" + b]
                sw = (pa != pb) & (z["conf_" + b] > z["conf_" + a])
                m = int(sw.sum())
                if m < MIN_M:
                    continue
                rows.append({"domain": dom, "a": a, "b": b,
                             "m": m, "D": m / n})
    return rows


def intervals(nidx):
    """All (lo, hi) index pairs with 0 <= lo <= hi <= nidx-1."""
    out = []
    for lo in range(nidx):
        for hi in range(lo, nidx):
            out.append((lo, hi))
    return out


def solve_cell(cell, k, grid=GRID):
    m, D = cell["m"], cell["D"]
    kk = min(k, m)                   # cannot draw more labels than cases
    us = sorted(set(int(round(v)) for v in np.linspace(0, m, grid)))
    nidx = len(us)
    ivs = intervals(nidx)
    nX = kk + 1
    nV = nX * len(ivs)

    Pm = np.zeros((nidx, nX))
    for i, u in enumerate(us):
        pm = hypergeom.pmf(np.arange(nX), m, u, kk)
        Pm[i, :] = np.nan_to_num(pm, nan=0.0)
    pbar = Pm.mean(axis=0)          # marginal under the uniform prior

    # objective: expected width under the uniform prior over us
    c = np.zeros(nV)
    for x in range(nX):
        for j, (lo, hi) in enumerate(ivs):
            c[x * len(ivs) + j] = pbar[x] * (us[hi] - us[lo]) * D / m

    A = lil_matrix((nidx + nX, nV))
    bvec = np.zeros(nidx + nX)
    for i in range(nidx):
        bvec[i] = -(1.0 - ALPHA)          # -sum >= -(1-alpha)
        for x in range(nX):
            p = Pm[i, x]
            if p <= 0:
                continue
            for j, (lo, hi) in enumerate(ivs):
                if lo <= i <= hi:
                    A[i, x * len(ivs) + j] = -p
    for x in range(nX):
        for j in range(len(ivs)):
            A[nidx + x, x * len(ivs) + j] = 1.0
        bvec[nidx + x] = 1.0

    res = linprog(c, A_ub=A.tocsr(), b_ub=bvec, bounds=(0, None), method="highs")
    if not res.success:
        return {"ok": False, "msg": res.message}
    return {"ok": True, "value": float(res.fun), "n_vars": nV, "n_cons": nidx + nX}


def solve_cell_minimax(cell, k, grid=GRID):
    """Minimise the worst-case expected width over the grid populations.

    Variables: interval choice y[x, I] plus a scalar t.  Constraint t >= E_u[width]
    for every grid u.  The optimum is a lower bound on the worst-case expected
    width of any procedure with coverage at least 1 - alpha on those populations.
    """
    m, D = cell["m"], cell["D"]
    kk = min(k, m)
    us = sorted(set(int(round(v)) for v in np.linspace(0, m, grid)))
    nidx = len(us)
    ivs = intervals(nidx)
    nX = kk + 1
    nV = nX * len(ivs)
    nTot = nV + 1                      # last variable is t

    Pm = np.zeros((nidx, nX))
    for i, u in enumerate(us):
        Pm[i, :] = np.nan_to_num(hypergeom.pmf(np.arange(nX), m, u, kk), nan=0.0)

    c = np.zeros(nTot)
    c[-1] = 1.0

    width = np.array([(us[hi] - us[lo]) * D / m for (lo, hi) in ivs])

    A = lil_matrix((2 * nidx, nTot))
    b = np.zeros(2 * nidx)
    # coverage rows
    for i in range(nidx):
        b[i] = -(1.0 - ALPHA)
        for x in range(nX):
            p = Pm[i, x]
            if p <= 0:
                continue
            for j, (lo, hi) in enumerate(ivs):
                if lo <= i <= hi:
                    A[i, x * len(ivs) + j] = -p
    # expectation rows: sum_x sum_j P_u(x) width_j y <= t
    for i in range(nidx):
        r = nidx + i
        for x in range(nX):
            p = Pm[i, x]
            if p <= 0:
                continue
            for j in range(len(ivs)):
                A[r, x * len(ivs) + j] = p * width[j]
        A[r, nV] = -1.0

    # equality: for every x the interval choice is a distribution
    Aeq = lil_matrix((nX, nTot))
    beq = np.ones(nX)
    for x in range(nX):
        for j in range(len(ivs)):
            Aeq[x, x * len(ivs) + j] = 1.0

    res = linprog(c, A_ub=A.tocsr(), b_ub=b, A_eq=Aeq.tocsr(), b_eq=beq,
                  bounds=(0, None), method="highs")
    if not res.success:
        return {"ok": False, "msg": res.message}
    return {"ok": True, "value": float(res.fun), "n_vars": nTot, "n_cons": 2 * nidx + nX}


def main():
    mode = "bayes"
    if len(sys.argv) > 1:
        mode = sys.argv[1].lstrip("-")
    pilot = mode == "pilot"
    grid = int(sys.argv[2]) if len(sys.argv) > 2 else GRID
    solver = solve_cell_minimax if mode == "minimax" else solve_cell
    cells = load_cells()
    if pilot:
        cells = [c for c in cells if c["domain"] == "crcval"
                 and c["a"] == "physics" and c["b"] == "resnet18"]
    ladder = json.load(open(os.path.join(REV, "results_ladder_cp_v2.json"), encoding="utf-8"))
    cp_mean = {int(r["k"]): float(r["mean_width"]) for r in ladder["rows"]}
    tp = json.load(open(os.path.join(REV, "results_two_point_bound.json"), encoding="utf-8"))
    tp_mean = {int(k): v["mean_bound"] for k, v in tp["summary"].items()}

    ks = [25] if pilot else [25, 50, 100]
    rows = []
    for c in cells:
        for k in ks:
            t0 = time.time()
            r = solver(c, k, grid=grid)
            rec = {"domain": c["domain"], "a": c["a"], "b": c["b"],
                   "m": c["m"], "D": round(c["D"], 12), "k": k,
                   "seconds": round(time.time() - t0, 1)}
            rec.update(r)
            rows.append(rec)
            print("%-8s %-11s->%-11s m=%4d k=%3d  %s"
                  % (c["domain"], c["a"], c["b"], c["m"], k,
                     ("bound=%.5f (%.1fs)" % (r["value"], rec["seconds"]))
                     if r["ok"] else r["msg"]), flush=True)

    out = {"config": {"alpha": ALPHA, "grid": grid, "ks": ks, "pilot": pilot,
                      "mode": mode,
                      "support": "one-sided z in {0,+1}",
                      "note": ("Bayes-optimal expected width under a uniform prior; "
                               "valid lower bound, allows randomised procedures")
                              if mode != "minimax" else
                              ("minimax over the grid populations of the expected "
                               "width; valid lower bound on worst-case expected width")},
           "cells": rows}
    out_path = OUT if mode != "minimax" else OUT.replace(
        "results_minimax_bound.json", "results_minimax_strict.json")
    if grid != GRID:
        out_path = out_path.replace(".json", "_g%d.json" % grid)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", out_path)
    for k in ks:
        vals = [r["value"] for r in rows if r["k"] == k and r.get("ok")]
        if vals:
            print("k=%d  mean_lp=%.5f  cp_mean=%.5f  two_point=%.5f"
                  % (k, np.mean(vals), cp_mean[k], tp_mean[k]))


if __name__ == "__main__":
    main()

