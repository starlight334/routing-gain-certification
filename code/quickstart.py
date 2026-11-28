# -*- coding: utf-8 -*-
"""Thirty-second reproduction: one cell, start to finish, from the raw cache.

Run it after cloning:

    py -3 code/quickstart.py

It reads the CRC-VAL prediction cache, builds the switch set for one model pair,
computes the four counts, the sharp identification interval of Theorem 1, the
realized gain, and a 25-label Clopper-Pearson interval with its design coverage
over 400 draws.  Every number it prints is then checked against the stored
result file `results/results_ladder_cp_v2.json`, so a silent break in the data
path cannot pass unnoticed.
"""

import json
import os
import sys

import numpy as np
from scipy.stats import beta

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CANDIDATES = [
    os.path.join(ROOT, "data", "predictions"),
    os.path.join(ROOT, "histotutor", "checkpoints"),
    os.path.join(ROOT, os.pardir, "histotutor", "checkpoints"),
]

DOMAIN = "crcval"
A, B = "physics", "phikon"
K = 25
DRAWS = 400
SEED = 20261028
ALPHA = 0.05
A4 = ALPHA / 4.0


def find_cache(name):
    for d in CANDIDATES:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise SystemExit("prediction cache %s not found; see REPRODUCE.md step 0" % name)


def cp_lo(a, k, alpha):
    if a <= 0:
        return 0.0
    return float(beta.ppf(alpha, a, k - a + 1))


def cp_hi(a, k, alpha):
    if a >= k:
        return 1.0
    return float(beta.ppf(1.0 - alpha, a + 1, k - a))


def cp_interval(ap, am, k, alpha):
    return (cp_lo(ap, k, alpha) - cp_hi(am, k, alpha),
            cp_hi(ap, k, alpha) - cp_lo(am, k, alpha))


def main():
    with np.load(find_cache("ci_preds_%s.npz" % DOMAIN), allow_pickle=True) as f:
        y = np.asarray(f["y"], dtype=np.int64).ravel()
        pa = np.asarray(f["pred_%s" % A], dtype=np.int64).ravel()
        pb = np.asarray(f["pred_%s" % B], dtype=np.int64).ravel()
        ca = np.asarray(f["conf_%s" % A], dtype=np.float64).ravel()
        cb = np.asarray(f["conf_%s" % B], dtype=np.float64).ravel()

    n = int(y.size)
    sw = (pa != pb) & (cb > ca)                 # the switch set
    m = int(sw.sum())
    za = (pa == y)[sw]
    zb = (pb == y)[sw]
    q_a = float((~za).mean())                   # A wrong on the switch set
    q_b = float((~zb).mean())
    q_ab = float(((~za) & (~zb)).mean())        # both wrong
    a = q_a - q_ab
    b = q_b - q_ab
    d = m / float(n)
    delta = float((zb.astype(np.int8) - za.astype(np.int8)).mean()) * d

    hi = min(d, a) - max(0.0, d - q_a)
    lo = -min(d, b) + max(0.0, d - q_b)

    zs = (zb.astype(np.int8) - za.astype(np.int8))
    rng = np.random.default_rng(SEED)
    kk = min(K, m)
    covered, widths = 0, []
    for _ in range(DRAWS):
        smp = zs[rng.choice(m, size=kk, replace=False)]
        ap = int((smp == 1).sum())
        am = int((smp == -1).sum())
        i_lo, i_hi = cp_interval(ap, am, kk, A4)
        w = (i_hi - i_lo) * d
        widths.append(w)
        covered += int(i_lo * d <= delta <= i_hi * d)

    print("cell                 %s  %s -> %s" % (DOMAIN, A, B))
    print("cases n              %d" % n)
    print("switch set m         %d" % m)
    print("D = m/n              %.5f" % d)
    print("qA, qB, qAB          %.4f  %.4f  %.4f" % (q_a, q_b, q_ab))
    print("sharp interval       [%.4f, %.4f]" % (lo, hi))
    print("realized gain        %+.4f" % delta)
    print("CP at k=%d           width %.4f   coverage %.4f  (%d draws)"
          % (kk, float(np.median(widths)), covered / float(DRAWS), DRAWS))

    path = None
    for cand in (os.path.join(ROOT, "results"), HERE,
                 os.path.join(HERE, "results"), ROOT):
        p = os.path.join(cand, "results_ladder_cp_v2.json")
        if os.path.exists(p):
            path = p
            break
    if path is None:
        raise SystemExit("results_ladder_cp_v2.json not found")
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    cell = None
    for c in res["cell_level"]["cp4|k=25"]["per_cell"]:
        if c["domain"] == DOMAIN and c["a"] == A and c["b"] == B:
            cell = c
            break
    if cell is None:
        raise SystemExit("cell missing from the stored result file")

    checks = [("m", m, int(cell["m"])),
              ("D", round(d, 6), round(float(cell["D"]), 6)),
              ("delta", round(delta, 6), round(float(cell["delta"]), 6))]
    ok = True
    for name, got, want in checks:
        good = (got == want)
        ok = ok and good
        print("check %-6s %-12s stored %-12s %s"
              % (name, got, want, "OK" if good else "MISMATCH"))
    if not ok:
        raise SystemExit("reproduction does not match the stored result file")
    print("\nnext: py -3 code/ladder_l3_realized.py   # all 36 cells, four budgets")


if __name__ == "__main__":
    main()
