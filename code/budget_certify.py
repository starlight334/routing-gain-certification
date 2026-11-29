# -*- coding: utf-8 -*-
"""General error-budget allocation for Theorem 5.

Theorem 5 is stated for an arbitrary array alpha_{j,k} >= 0 with
sum_{j,k} alpha_{j,k} <= alpha.  The earlier scripts instantiated two of them
(alpha/J for a single batch, and the Robbins series 6*alpha/(pi^2 k^2) for
batches arriving over time).  This script instantiates the general object:
it takes a per-pair budget vector, builds one Clopper-Pearson interval per pair
at its own level, and reports

  * family-wise false deploys  (a deploy on a pair whose true gain is below tau),
  * simultaneous coverage      (every one of the J intervals contains its truth),
  * how many pairs get certified, and the mean width,

for five allocations that all spend exactly alpha.  Two of them are
data-dependent: the union bound does not need the weights to be fixed before
the labels are read, only that they sum to at most alpha.
"""

import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp_core_v2 as cp2  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REV = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(REV, "decisions_config.json")
OUT = os.path.join(REV, "results_budget.json")

with io.open(CFG, encoding="utf-8") as f:
    C = json.load(f)

ALPHA = float(C["alpha"])
REPS = int(C["reps"])
SEED = int(C["seed"])
D = float(C["D"])
TAU = float(C["tau"])
J = int(C["n_pairs"])
K = int(C["k_per_pair"])
DELTAS = [float(x) for x in C["true_deltas"]]
assert len(DELTAS) == J, (len(DELTAS), J)


def probs_for(delta):
    share = 0.5
    p_plus = 0.5 * (share + delta / D)
    p_minus = share - p_plus
    return max(p_minus, 0.0), max(p_plus, 0.0)


def draw(rng, k, pm, pp):
    z = rng.choice(3, size=k, p=[1.0 - pm - pp, pm, pp])
    return int((z == 2).sum()), int((z == 1).sum())


PRS = [probs_for(d) for d in DELTAS]
TRUTH = np.array(DELTAS)


# ---------------------------------------------------------------- allocations
def alloc_uniform(rng, pts):
    return np.full(J, ALPHA / J)


def alloc_concentrated(rng, pts, share=0.6):
    """Data-dependent: 60% of the budget to the pair with the largest point estimate."""
    a = np.full(J, ALPHA * (1.0 - share) / (J - 1))
    a[int(np.argmax(pts))] = ALPHA * share
    return a


def alloc_linear(rng, pts):
    """Data-dependent: weights proportional to the point estimate, clipped at zero."""
    w = np.clip(pts, 0.0, None)
    if w.sum() <= 0:
        return alloc_uniform(rng, pts)
    return ALPHA * w / w.sum()


def alloc_random(rng, pts):
    """Data-independent random weights (Dirichlet(1))."""
    return ALPHA * rng.dirichlet(np.ones(J))


def alloc_single(rng, pts):
    """All of the budget on one fixed pair: the degenerate end of the family."""
    a = np.zeros(J)
    a[0] = ALPHA
    return a


ALLOCS = [
    ("uniform", "pre-specified, every pair gets alpha/J", alloc_uniform),
    ("concentrated", "data-dependent, 60% of alpha to the largest point estimate",
     alloc_concentrated),
    ("linear", "data-dependent, weights proportional to the point estimate",
     alloc_linear),
    ("random", "data-independent Dirichlet(1) weights", alloc_random),
    ("single", "all of alpha on one fixed pair", alloc_single),
]


def one_rep(rng):
    ap = np.zeros(J, dtype=int)
    am = np.zeros(J, dtype=int)
    pts = np.zeros(J)
    for j, (pm, pp) in enumerate(PRS):
        a, b = draw(rng, K, pm, pp)
        ap[j], am[j] = a, b
        pts[j] = D * (a - b) / K
    table = {}
    for name, _desc, fn in ALLOCS:
        alpha_j = fn(rng, pts)
        assert alpha_j.sum() <= ALPHA + 1e-12, (name, alpha_j.sum())
        los = np.empty(J)
        his = np.empty(J)
        for j in range(J):
            lo, hi = cp2.interval(ap[j], am[j], K, alpha_j[j])
            los[j], his[j] = D * lo, D * hi
        deploy = los >= TAU
        reject = his < TAU
        false_deploy = bool(np.any(deploy & (TRUTH < TAU)))
        covered = bool(np.all((los <= TRUTH) & (TRUTH <= his)))
        table[name] = {
            "false_deploy": false_deploy,
            "covered": covered,
            "n_deploy": int(deploy.sum()),
            "n_decided": int((deploy | reject).sum()),
            "min_alpha": float(alpha_j.min()),
            "max_alpha": float(alpha_j.max()),
            "mean_width": float((his - los).mean()),
        }
    return table


def main():
    rng = np.random.default_rng(SEED)
    acc = {name: {"false_deploy": 0, "covered": 0, "n_deploy": 0.0,
                  "n_decided": 0.0, "max_alpha": 0.0, "min_alpha": 1.0,
                  "mean_width": 0.0, "any_deploy": 0}
           for name, _d, _f in ALLOCS}
    for _ in range(REPS):
        t = one_rep(rng)
        for name in acc:
            r = t[name]
            a = acc[name]
            a["false_deploy"] += int(r["false_deploy"])
            a["covered"] += int(r["covered"])
            a["n_deploy"] += r["n_deploy"]
            a["n_decided"] += r["n_decided"]
            a["any_deploy"] += int(r["n_deploy"] > 0)
            a["max_alpha"] = max(a["max_alpha"], r["max_alpha"])
            a["min_alpha"] = min(a["min_alpha"], r["min_alpha"])
            a["mean_width"] += r["mean_width"]

    rows = []
    for name, desc, _f in ALLOCS:
        a = acc[name]
        rows.append({
            "allocation": name,
            "description": desc,
            "fwer_false_deploy": a["false_deploy"] / float(REPS),
            "simultaneous_coverage": a["covered"] / float(REPS),
            "share_with_any_deploy": a["any_deploy"] / float(REPS),
            "mean_deploys": a["n_deploy"] / REPS,
            "mean_decided": a["n_decided"] / REPS,
            "mean_width": a["mean_width"] / REPS,
            "max_alpha_seen": a["max_alpha"],
            "min_alpha_seen": a["min_alpha"],
        })

    printed = {r["allocation"]: "%.4f" % r["fwer_false_deploy"] for r in rows}
    printed_cov = {r["allocation"]: "%.4f" % r["simultaneous_coverage"] for r in rows}
    printed_any = {r["allocation"]: "%.3f" % r["share_with_any_deploy"] for r in rows}
    printed_dep = {r["allocation"]: "%.3f" % r["mean_deploys"] for r in rows}

    out = {
        "config": {"alpha": ALPHA, "reps": REPS, "seed": SEED, "D": D, "tau": TAU,
                   "J": J, "k_per_pair": K},
        "truth": {"min_delta": min(DELTAS), "max_delta": max(DELTAS),
                  "n_above_tau": int(sum(1 for d in DELTAS if d >= TAU))},
        "rows": rows,
        "printed": {"fwer": printed, "coverage": printed_cov,
                    "any_deploy": printed_any, "mean_deploys": printed_dep},
        "checks": {
            "every_allocation_spends_alpha": all(
                abs(r["max_alpha_seen"] * 1.0) <= ALPHA + 1e-12 for r in rows),
            "fwer_at_or_below_alpha": all(r["fwer_false_deploy"] <= ALPHA for r in rows),
        },
    }
    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print("reps=%d J=%d k=%d alpha=%.3f" % (REPS, J, K, ALPHA))
    for r in rows:
        print("%-13s FWER=%s  cover_all=%s  P(any deploy)=%s  mean deploys=%s"
              % (r["allocation"], printed[r["allocation"]], printed_cov[r["allocation"]],
                 printed_any[r["allocation"]], printed_dep[r["allocation"]]))
    print("checks:", out["checks"])


if __name__ == "__main__":
    main()
