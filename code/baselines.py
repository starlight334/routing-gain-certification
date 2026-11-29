# -*- coding: utf-8 -*-
"""Utility comparison under a matched label budget.

Every method receives the same k labels, drawn at random from the switch set,
and is evaluated on the held-out part of the switch set.  Two decision
granularities coexist in the literature and we score both on the same scale:
the error rate of the resulting system.

  oracle_case   route each held-out case to B iff B is right and A is wrong
  oracle_cell   deploy the cell iff the population gain is positive
  certified     four-tail Clopper-Pearson interval on the k labels, in gain
                units (delta = D * z); deploy if lo >= tau, reject if hi < tau,
                audit otherwise.  Deploy routes every held-out case to B.
  gap           case-level rule: route to B iff the confidence gap exceeds a
                threshold chosen on the k labels to minimise held-out error
  l2d           case-level rule: two logistic regressions on the k labels
                (is A right, is B right); route to B when the difference of the
                predicted probabilities is positive
"""

import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp_core_v2 as cp

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.abspath(os.path.join(HERE, "..", "..", "histotutor", "checkpoints"))
OUT = os.path.join(HERE, "results_baselines.json")

MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
DOMAINS = ["crcval", "nct9000", "pm7180"]
KS = [25, 50, 100]
REPS = 200
SEED = 20261128
TAU = 0.02
ALPHA = 0.05
MIN_M = 40


def cell_data(npz, a, b):
    pa, pb = npz["pred_%s" % a], npz["pred_%s" % b]
    ca, cb = npz["conf_%s" % a], npz["conf_%s" % b]
    y = npz["y"]
    ra, rb = pa == y, pb == y
    sw = (pa != pb) & (cb > ca)
    idx = np.where(sw)[0]
    n_tot = len(y)
    m = len(idx)
    z = np.where(rb & ~ra, 1.0, np.where(ra & ~rb, -1.0, 0.0))[idx]
    return {
        "idx": idx, "m": m, "n": n_tot, "D": m / n_tot,
        "ra": ra, "rb": rb, "z": z,
        "gap": (cb - ca), "ca": ca, "cb": cb, "agree": (pa == pb),
    }


def sys_error(d, idx_eval, route_b):
    ra = d["ra"][idx_eval]
    rb = d["rb"][idx_eval]
    err = np.where(route_b, ~rb, ~ra)
    return float(err.mean())


def run_cell(d, k, rng):
    m = d["m"]
    if m < MIN_M or k > m:
        return None
    idx = d["idx"]
    sel = rng.choice(m, size=k, replace=False)
    mask = np.zeros(m, bool)
    mask[sel] = True
    hold_mask = ~mask
    hold = idx[hold_mask]
    if hold.size == 0:
        return None

    base = float((~d["ra"][hold]).mean())
    out = {"n_hold": float(hold.size)}

    # oracle, case granularity
    out["oracle_case"] = base - sys_error(d, hold, d["rb"][hold] & ~d["ra"][hold])
    # oracle, cell granularity
    delta_true = float(d["z"].mean())          # switch-set units
    out["oracle_cell"] = max(0.0, delta_true)

    # certified
    zs = d["z"][sel]
    ap = int((zs > 0).sum())
    am = int((zs < 0).sum())
    lo, hi = cp.interval(ap, am, k, ALPHA)
    tau_z = TAU / d["D"]          # tau is stated in gain units; z lives on the switch set
    lo_g, hi_g = lo, hi
    if lo_g >= tau_z:
        action = "deploy"
        out["certified"] = base - sys_error(d, hold, np.ones(hold.size, bool))
    elif hi_g < tau_z:
        action = "reject"
        out["certified"] = 0.0
    else:
        action = "audit"
        out["certified"] = 0.0
    out["certified_is_deploy"] = 1.0 if action == "deploy" else 0.0
    out["certified_is_audit"] = 1.0 if action == "audit" else 0.0
    out["certified_is_reject"] = 1.0 if action == "reject" else 0.0
    out["delta_true"] = delta_true
    out["certified_false_deploy"] = 1.0 if (action == "deploy" and delta_true < 0) else 0.0

    # plug-in rule: same action space, point estimate instead of a certificate
    zbar = float(zs.mean()) * d["D"]
    if zbar > TAU:
        out["plugin"] = base - sys_error(d, hold, np.ones(hold.size, bool))
        out["plugin_is_deploy"] = 1.0
        out["plugin_false_deploy"] = 1.0 if delta_true < 0 else 0.0
    else:
        out["plugin"] = 0.0
        out["plugin_is_deploy"] = 0.0
        out["plugin_false_deploy"] = 0.0
    out["plugin_is_audit"] = 0.0

    # gap rule: threshold chosen on the labelled cases to minimise error there
    g_s = d["gap"][idx][sel]
    ra_s, rb_s = d["ra"][idx][sel], d["rb"][idx][sel]
    best, best_thr = 1e9, None
    for q in np.linspace(0.0, 0.95, 20):
        thr = np.quantile(g_s, q) if q > 0 else -1e9
        pick = g_s >= thr
        err = float(np.mean(np.where(pick, ~rb_s, ~ra_s)))
        if err < best:
            best, best_thr = err, thr
    if best_thr is None:
        out["gap"] = 0.0
    else:
        pick_hold = d["gap"][hold] >= best_thr
        out["gap"] = base - sys_error(d, hold, pick_hold)
        out["gap_route_share"] = float(pick_hold.mean())

    # learned deferral
    X = np.column_stack([d["ca"][idx], d["cb"][idx], d["gap"][idx], d["agree"][idx].astype(float)])
    try:
        m_a = LogisticRegression(max_iter=1000).fit(X[sel], ra_s)
        m_b = LogisticRegression(max_iter=1000).fit(X[sel], rb_s)
        p = m_b.predict_proba(X[hold_mask])[:, 1] - m_a.predict_proba(X[hold_mask])[:, 1]
        pick_hold = p > 0
        out["l2d"] = base - sys_error(d, hold, pick_hold)
        out["l2d_route_share"] = float(pick_hold.mean())
    except Exception:
        return None
    return out


def main():
    rows = []
    for dom in DOMAINS:
        npz = np.load(os.path.join(CKPT, "ci_preds_%s.npz" % dom), allow_pickle=True)
        for a in MODELS:
            for b in MODELS:
                if a == b:
                    continue
                d = cell_data(npz, a, b)
                for k in KS:
                    rng = np.random.default_rng(abs(hash((dom, a, b, k, SEED))) % (2**32))
                    acc = {}
                    for _ in range(REPS):
                        r = run_cell(d, k, rng)
                        if r is None:
                            break
                        for key, val in r.items():
                            acc.setdefault(key, []).append(val)
                    if not acc:
                        continue
                    row = {"domain": dom, "a": a, "b": b, "k": k, "m": d["m"]}
                    for key, vals in acc.items():
                        row[key] = float(np.mean(vals))
                    rows.append(row)

    pooled = {}
    for k in KS:
        sub = [r for r in rows if r["k"] == k]
        pooled["k=%d" % k] = {
            key: float(np.mean([r[key] for r in sub]))
            for key in ("oracle_case", "oracle_cell", "certified", "gap", "l2d", "plugin",
                        "certified_is_deploy", "certified_is_audit", "certified_is_reject",
                        "plugin_is_deploy", "plugin_false_deploy", "certified_false_deploy",
                        "gap_route_share", "l2d_route_share", "delta_true")
        }
        for key in ("certified", "gap", "l2d"):
            vals = [r[key] for r in sub]
            pooled["k=%d" % k][key + "_median"] = float(np.median(vals))
            pooled["k=%d" % k][key + "_share_above_gap"] = float(
                np.mean([r[key] > r["gap"] + 1e-12 for r in sub])
            )
        pooled["k=%d" % k]["certified_share_above_l2d"] = float(
            np.mean([r["certified"] > r["l2d"] + 1e-12 for r in sub])
        )
        pooled["k=%d" % k]["certified_share_above_oracle_cell"] = float(
            np.mean([r["certified"] > r["oracle_cell"] + 1e-12 for r in sub])
        )

    doc = {"config": {"ks": KS, "reps": REPS, "seed": SEED, "tau": TAU,
                      "alpha": ALPHA, "min_m": MIN_M,
                      "n_cells": len({(r["domain"], r["a"], r["b"]) for r in rows})},
           "pooled": pooled, "rows": rows}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(pooled, indent=1))


if __name__ == "__main__":
    main()
