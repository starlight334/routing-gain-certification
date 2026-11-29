# -*- coding: utf-8 -*-
"""Cross-modality scale-up: four model variants on four MedMNIST cohorts.

Each cache holds hand-crafted (85-d) and texture (466-d) features for the
official train/test split.  Models are fitted on the train split and scored on
the test split, so every test case is predicted by a model that never saw it.
Cells are then built with the same definitions as the manuscript.
"""

import json
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"C:\Users\16948\Documents\医学教育"
CKPT = os.path.join(ROOT, "histotutor", "checkpoints")
OUT = os.path.join(ROOT, "audit_before_fusion_20261126", "revision")
SEED = 20261128

COHORTS = ["bloodmnist", "dermamnist", "octmnist", "organamnist"]
LABEL = {"bloodmnist": "BloodMNIST", "dermamnist": "DermaMNIST",
         "octmnist": "OCTMNIST", "organamnist": "OrganAMNIST"}

MODELS = {
    "logit85": ("F", "logit"),
    "rf85": ("F", "rf"),
    "logit466": ("T", "logit"),
    "mlp466": ("T", "mlp"),
}


def fit_predict(kind, Xtr, ytr, Xte):
    if kind == "logit":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, n_jobs=-1))
    elif kind == "rf":
        m = make_pipeline(StandardScaler(),
                          RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1))
    else:
        m = make_pipeline(StandardScaler(),
                          MLPClassifier(hidden_layer_sizes=(32,), max_iter=400,
                                        random_state=SEED))
    m.fit(Xtr, ytr)
    P = m.predict_proba(Xte)
    return P.argmax(1), P.max(1)


def cells(pred, conf, y, models):
    """Directed pairs with the manuscript's q_A, q_B, q_AB and D."""
    out = []
    n = len(y)
    correct = {m: (pred[m] == y) for m in models}
    for a in models:
        for b in models:
            if a == b:
                continue
            sw = (pred[a] != pred[b]) & (conf[b] > conf[a])
            m_sw = int(sw.sum())
            if m_sw < 40:
                continue
            ra, rb = ~correct[a][sw], ~correct[b][sw]
            qA = float(ra.mean())
            qB = float(rb.mean())
            qAB = float((ra & rb).mean())
            D = m_sw / n
            delta = D * float((rb.astype(np.int8) - ra.astype(np.int8)).mean())
            A = qA - qAB
            B = qB - qAB
            hi = min(D, A) - max(0.0, D - qA)
            lo = -min(D, B) + max(0.0, D - qB)
            feas = (qA + qB - qAB <= 1 + 1e-12) and (D <= qA + qB - qAB + 1e-12) \
                and (qAB <= min(qA, qB) + 1e-12)
            out.append({"a": a, "b": b, "m": m_sw, "D": round(D, 6), "qA": round(qA, 6),
                        "qB": round(qB, 6), "qAB": round(qAB, 6), "delta": round(delta, 6),
                        "lo": round(lo, 6), "hi": round(hi, 6), "feasible": bool(feas),
                        "deploy": bool(lo >= 0.0), "reject": bool(hi < 0.0),
                        "audit": bool(not (lo >= 0.0) and not (hi < 0.0))})
    return out


report = {"cohorts": {}, "pooled": {}}
all_cells = []
for ch in COHORTS:
    z = np.load(os.path.join(CKPT, "medmnist_%s_cache.npz" % ch), allow_pickle=True)
    yte = z["yte"].astype(np.int64)
    pred, conf, acc = {}, {}, {}
    for name, (feat, kind) in MODELS.items():
        k1 = "Ftr85" if feat == "F" else "Ttr466"
        k2 = "Fte85" if feat == "F" else "Tte466"
        p, c = fit_predict(kind, z[k1].astype(np.float64), z["ytr"].astype(np.int64),
                           z[k2].astype(np.float64))
        pred[name], conf[name] = p, c
        acc[name] = round(float((p == yte).mean()), 6)
    cs = cells(pred, conf, yte, list(MODELS))
    all_cells += [dict(c, cohort=LABEL[ch]) for c in cs]
    report["cohorts"][ch] = {"n_test": int(len(yte)), "n_classes": int(len(np.unique(yte))),
                             "accuracy": acc, "n_cells": len(cs)}

n_feas = sum(1 for c in all_cells if c["feasible"])
dep = sum(1 for c in all_cells if c["deploy"])
rej = sum(1 for c in all_cells if c["reject"])
aud = sum(1 for c in all_cells if c["audit"])
report["pooled"] = {"n_cells": len(all_cells), "n_feasible": n_feas,
                    "deploy_tau0": dep, "reject_tau0": rej, "audit_tau0": aud,
                    "median_width": round(float(np.median([c["hi"] - c["lo"] for c in all_cells])), 6),
                    "median_D": round(float(np.median([c["D"] for c in all_cells])), 6),
                    "cells": all_cells}

json.dump(report, open(os.path.join(OUT, "results_scale_cohorts.json"), "w", encoding="utf-8"),
          indent=1)
print(json.dumps(report["pooled"] | {"cells": None}, default=str))
for ch, v in report["cohorts"].items():
    print(ch, v["n_test"], v["n_classes"], v["n_cells"], v["accuracy"])
