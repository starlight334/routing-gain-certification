"""Four labelling designs for the same estimand, at the same label budget.

The estimand is the rule's gain on a cell,
    Delta = D * mean_C(z),   z = 1{B right} - 1{A right},
where C is the changed set.  D is label-free; mean_C(z) is what the labels buy.

D1 uniform      SRS(k) from C, plain interval with finite-population correction.
D2 stratified   pre-registered proportional allocation across two gap strata,
                stratified estimator, design-based variance.  Valid.
D3 split        half the budget drawn uniformly (stage A), the other half sent
                to whichever stratum stage A says has the higher mean (stage B).
                The choice uses A only, and inside the chosen stratum the
                combined sample is still an SRS, so the stratified formula
                remains valid.  This is "selection + sample splitting".
D4 active       the k largest gaps, averaged with the uniform-sampling formula.
                Selection uses the labels being averaged.  This is the design
                that broke coverage in the earlier run.
"""
import json
import os

import numpy as np

CKPT = r"C:\Users\16948\Documents\医学教育\histotutor\checkpoints"
DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
K_GRID = [25, 50, 100]
DRAWS = 200
SEED = 20261028
Z95 = 2.5758
OUT = r"C:\Users\16948\Documents\医学教育\audit_before_fusion_20261126\revision\results_selection_safe_v2_99.json"


def cells():
    out = []
    for dom in DOMAINS:
        f = np.load(os.path.join(CKPT, "ci_preds_%s.npz" % dom))
        y = f["y"]
        pred = {m: f["pred_%s" % m] for m in MODELS}
        conf = {m: f["conf_%s" % m] for m in MODELS}
        n = len(y)
        for a in MODELS:
            for b in MODELS:
                if a == b:
                    continue
                ca = pred[a] == y
                cb = pred[b] == y
                sw = (pred[a] != pred[b]) & (conf[b] > conf[a])
                m = int(sw.sum())
                if m < 40:
                    continue
                z = (cb.astype(np.int8) - ca.astype(np.int8))[sw]
                gap = np.abs(conf[b] - conf[a])[sw]
                order = np.argsort(-gap)
                out.append({
                    "dom": dom, "a": a, "b": b, "n": n, "m": m,
                    "D": m / float(n), "z": z,
                    "strata": np.argsort(order) >= m // 2,   # gap rank, 0/1
                    "gap_order": order,
                    "delta": (m / float(n)) * float(z.mean()),
                })
    return out


def strat_ci(z, strata, m, k, shares, rng):
    """Proportional / fixed-share design.  Returns (lo, hi, ok)."""
    vals, ws, vs = [], [], []
    for s in (0, 1):
        idx = np.where(strata == s)[0]
        N = len(idx)
        if N == 0:
            continue
        n = int(round(k * shares[s]))
        n = min(n, N)
        if n < 2:
            return 0.0, 0.0, False
        smp = rng.choice(idx, size=n, replace=False)
        mu = float(z[smp].mean())
        v = float(z[smp].var(ddof=1))
        vals.append(mu * N / m)
        vs.append((N / m) ** 2 * max(0.0, 1 - n / float(N)) * v / n)
    if not vals:
        return 0.0, 0.0, False
    mu = sum(vals)
    se = float(np.sqrt(sum(vs)))
    return mu - Z95 * se, mu + Z95 * se, True


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for k in K_GRID:
        for name in ["uniform", "stratified", "split", "active"]:
            hit = 0
            tot = 0
            widths = []
            fails = 0
            for c in cells():
                z, st, m = c["z"], c["strata"], c["m"]
                kk = min(k, m)
                N0 = int((st == 0).sum())
                N1 = int((st == 1).sum())
                base = [N0 / float(m), N1 / float(m)]
                for _ in range(DRAWS):
                    if name == "uniform":
                        smp = rng.choice(m, size=kk, replace=False)
                        mu = float(z[smp].mean())
                        sd = float(z[smp].std(ddof=1))
                        h = Z95 * sd / np.sqrt(kk) * np.sqrt(max(0.0, 1 - kk / float(m)))
                        lo, hi = mu - h, mu + h
                    elif name == "stratified":
                        lo, hi, ok = strat_ci(z, st, m, kk, base, rng)
                        if not ok:
                            fails += 1
                            continue
                    elif name == "split":
                        nA = max(4, kk // 2)
                        A = rng.choice(m, size=nA, replace=False)
                        m0 = float(z[A][st[A] == 0].mean()) if (st[A] == 0).any() else -9
                        m1 = float(z[A][st[A] == 1].mean()) if (st[A] == 1).any() else -9
                        pick = 1 if m1 > m0 else 0
                        shares = [1.0, 0.0] if pick == 0 else [0.0, 1.0]
                        # stage B goes to the picked stratum; the other gets A only
                        vals, vs = [], []
                        ok = True
                        for s in (0, 1):
                            idx_all = np.where(st == s)[0]
                            N = len(idx_all)
                            if N == 0:
                                continue
                            nA_s = int((st[A] == s).sum())
                            if s == pick:
                                avail = np.setdiff1d(idx_all, A)
                                nB = min(kk - nA, len(avail))
                                smpB = rng.choice(avail, size=nB, replace=False)
                                smp = np.concatenate([A[st[A] == s], smpB])
                            else:
                                smp = A[st[A] == s]
                            n = len(smp)
                            if n < 2:
                                ok = False
                                break
                            vals.append(float(z[smp].mean()) * N / m)
                            vs.append((N / m) ** 2 * max(0.0, 1 - n / float(N))
                                      * float(z[smp].var(ddof=1)) / n)
                        if not ok:
                            fails += 1
                            continue
                        mu = sum(vals)
                        se = float(np.sqrt(sum(vs)))
                        lo, hi = mu - Z95 * se, mu + Z95 * se
                    else:  # active: the k largest gaps, uniform formula
                        smp = c["gap_order"][:kk]
                        mu = float(z[smp].mean())
                        sd = float(z[smp].std(ddof=1))
                        h = Z95 * sd / np.sqrt(kk) * np.sqrt(max(0.0, 1 - kk / float(m)))
                        lo, hi = mu - h, mu + h
                    lo *= c["D"]
                    hi *= c["D"]
                    tot += 1
                    hit += int(lo <= c["delta"] <= hi)
                    widths.append(hi - lo)
            rows.append({
                "k": k, "design": name,
                "coverage": hit / float(tot) if tot else 0.0,
                "mean_width": float(np.mean(widths)) if widths else 0.0,
                "n_eval": tot, "n_skipped": fails,
            })

    report = {"n_cells": len(cells()), "draws": DRAWS, "seed": SEED, "rows": rows}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    for r in rows:
        print("k=%3d %-10s cov=%.4f width=%.5f eval=%d skip=%d" % (
            r["k"], r["design"], r["coverage"], r["mean_width"],
            r["n_eval"], r["n_skipped"]))


if __name__ == "__main__":
    main()
