# -*- coding: utf-8 -*-
"""Stronger learned deferral baselines and risk-coverage curves.

Same protocol as baselines.py: each cell's switch set is split into k labelled
cases and the rest; every rule is fitted on the k labels and scored on the
held-out cases by the error rate of the resulting system.

Rules
  logit   two logistic regressions (is A right, is B right), route to B when
          the difference of the fitted probabilities is positive
  gbm     the same two targets with gradient-boosted trees
  mlp     the same two targets with a small feed-forward network
  ridge   direct ridge regression on z in {-1,0,+1}; route to B when the fitted
          value is positive

Risk-coverage: for the score-based rules we rank held-out cases by the fitted
score and route a fraction q, sweeping q on a fixed grid; the curve is averaged
over cells. The certified rule is reported on the label axis instead, because
it acts on the whole cell.
"""

import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp_core_v2 as cp

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.abspath(os.path.join(HERE, "..", "..", "histotutor", "checkpoints"))
OUT = os.path.join(HERE, "results_l2d_variants.json")

MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
DOMAINS = ["crcval", "nct9000", "pm7180"]
KS = [25, 50, 100]
REPS = 15
SEED = 20261128
TAU = 0.02
ALPHA = 0.05
MIN_M = 40
QS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
CERT_KS = [25, 50, 100, 200]


def cell_data(npz, a, b):
    pa, pb = npz["pred_%s" % a], npz["pred_%s" % b]
    ca, cb = npz["conf_%s" % a], npz["conf_%s" % b]
    y = npz["y"]
    ra, rb = pa == y, pb == y
    sw = (pa != pb) & (cb > ca)
    idx = np.where(sw)[0]
    m = len(idx)
    z = np.where(rb & ~ra, 1.0, np.where(ra & ~rb, -1.0, 0.0))[idx]
    return {"idx": idx, "m": m, "n": len(y), "D": m / len(y),
            "ra": ra, "rb": rb, "z": z,
            "gap": cb - ca, "ca": ca, "cb": cb}


def features(d, sel):
    ca, cb, g = d["ca"][sel], d["cb"][sel], d["gap"][sel]
    return np.column_stack([ca, cb, g, np.abs(g), ca * cb, (g > 0.1).astype(float)])


def sys_err(ra, rb, route):
    return float(np.where(route, ~rb, ~ra).mean())


def risk_curve(score, ra, rb):
    order = np.argsort(-score)
    out = []
    n = len(score)
    for q in QS:
        kq = int(round(q * n))
        route = np.zeros(n, bool)
        if kq > 0:
            route[order[:kq]] = True
        out.append(sys_err(ra, rb, route))
    return out


def fit_route(model, Xtr, ytr, Xte, threshold=0.0):
    model.fit(Xtr, ytr)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(Xte)[:, 1]
    return model.predict(Xte)


def run_cell(d, k, rng):
    m = d["m"]
    if m < MIN_M or k > m:
        return None
    idx = d["idx"]
    sel = rng.choice(m, size=k, replace=False)
    mask = np.zeros(m, bool)
    mask[sel] = True
    hold = idx[~mask]
    if hold.size < 1:
        return None

    Xtr, Xte = features(d, idx[sel]), features(d, hold)
    ra_tr, rb_tr = d["ra"][idx][sel], d["rb"][idx][sel]
    ra_te, rb_te = d["ra"][hold], d["rb"][hold]
    base = float((~ra_te).mean())
    out = {"n_hold": float(hold.size)}

    # two-target models
    for name, mk in (
        ("logit", lambda: LogisticRegression(max_iter=2000)),
        ("gbm", lambda: HistGradientBoostingClassifier(max_iter=60, random_state=SEED)),
        ("mlp", lambda: MLPClassifier(hidden_layer_sizes=(16,), max_iter=800,
                                      random_state=SEED)),
    ):
        try:
            pa = fit_route(mk(), Xtr, ra_tr, Xte)
            pb = fit_route(mk(), Xtr, rb_tr, Xte)
            score = pb - pa
            out[name] = base - sys_err(ra_te, rb_te, score > 0)
            if name == "mlp":
                out["rc_mlp"] = risk_curve(score, ra_te, rb_te)
                out["cov_mlp"] = float((score > 0).mean())
        except Exception:
            out[name] = None

    # direct regression on z
    try:
        r = Ridge(alpha=1.0).fit(Xtr, d["z"][sel])
        sc = r.predict(Xte)
        out["ridge"] = base - sys_err(ra_te, rb_te, sc > 0)
        out["rc_ridge"] = risk_curve(sc, ra_te, rb_te)
    except Exception:
        out["ridge"] = None

    # gap threshold, calibrated on the labelled cases (the classic rule)
    g_tr = d["gap"][idx][sel]
    best, best_q = 1e9, 0.0
    for q in np.linspace(0.0, 0.9, 17):
        thr = np.quantile(g_tr, q) if q > 0 else -1e9
        pick = g_tr >= thr
        e = float(np.mean(np.where(pick, ~rb_tr, ~ra_tr)))
        if e < best:
            best, best_q = e, q
    thr = np.quantile(g_tr, best_q) if best_q > 0 else -1e9
    out["gap"] = base - sys_err(ra_te, rb_te, d["gap"][hold] >= thr)
    out["rc_gap"] = risk_curve(d["gap"][hold], ra_te, rb_te)

    # certified, for the label axis
    zs = d["z"][sel]
    lo, hi = cp.interval(int((zs > 0).sum()), int((zs < 0).sum()), k, ALPHA)
    tau_z = TAU / d["D"]
    if lo >= tau_z:
        out["certified"] = base - sys_err(ra_te, rb_te, np.ones(hold.size, bool))
        out["cert_deploy"] = 1.0
    else:
        out["certified"] = 0.0
        out["cert_deploy"] = 0.0
    out["cert_audit"] = 1.0 if (lo < tau_z <= hi) else 0.0
    return out


def main():
    rows = []
    curves = {"mlp": [], "ridge": [], "gap": []}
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
                            if key.startswith("rc_"):
                                acc.setdefault(key, []).append(val)
                            elif isinstance(val, (int, float)):
                                acc.setdefault(key, []).append(float(val))
                    if not acc or "logit" not in acc:
                        continue
                    row = {"domain": dom, "a": a, "b": b, "k": k, "m": d["m"]}
                    for key, vals in acc.items():
                        if key.startswith("rc_"):
                            row[key] = np.mean(np.array(vals), axis=0).tolist()
                        else:
                            row[key] = float(np.mean(vals))
                    rows.append(row)
                    for key in curves:
                        col = "rc_" + key
                        if col in row:
                            curves[key].append(row[col])

    pooled = {}
    for k in KS:
        sub = [r for r in rows if r["k"] == k]
        pooled["k=%d" % k] = {
            key: float(np.mean([r[key] for r in sub]))
            for key in ("logit", "gbm", "mlp", "ridge", "gap", "certified",
                        "cert_deploy", "cert_audit", "cov_mlp")
            if all(r.get(key) is not None for r in sub)
        }
        pooled["k=%d" % k]["n_cells"] = len(sub)

    rc = {}
    for key, mats in curves.items():
        arr = np.array(mats)
        rc[key] = {"q": QS, "risk_mean": arr.mean(axis=0).tolist(),
                   "aurc": float(arr.mean())}

    doc = {"config": {"ks": KS, "reps": REPS, "seed": SEED, "tau": TAU,
                      "alpha": ALPHA, "min_m": MIN_M, "cert_ks": CERT_KS,
                      "n_cells": len({(r["domain"], r["a"], r["b"]) for r in rows})},
           "pooled": pooled, "risk_coverage": rc, "rows": rows}
    json.dump(doc, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps({"pooled": pooled, "aurc": {k: v["aurc"] for k, v in rc.items()}}, indent=1))


if __name__ == "__main__":
    main()


