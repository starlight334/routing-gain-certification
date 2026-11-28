# -*- coding: utf-8 -*-
"""Known-truth simulation for the design-based interval.

Questions a theory referee will ask, in order:

  1. Does the four-tail Clopper-Pearson interval keep its nominal level as the
     budget grows, and does its width shrink at the sqrt(k) rate?
  2. What constant does the width converge to, relative to the best
     normal-theory interval at the same budget?

For (2) there is a closed form.  Write p_+, p_- for the shares of cases the
second model repairs and the first model repairs, s_+^2 = p_+(1-p_+),
s_-^2 = p_-(1-p_-), and sigma^2 = p_+ + p_- - (p_+ - p_-)^2 = Var(z).  Then

    sqrt(k) * width_CP4   ->  2 * z_{1-a/4} * D * (s_+ + s_-) * sqrt(1-rho)
    sqrt(k) * width_opt   ->  2 * z_{1-a/2} * D * sigma        * sqrt(1-rho)

so the ratio tends to c(p) = (z_{1-a/4}/z_{1-a/2}) * (s_+ + s_-)/sigma, which
is at least 1.2743 and equals it only in the degenerate two-point case.  The
simulation checks both the rate and this constant.  Population is synthetic, so
Delta is known exactly.
"""

import json
import math
import os
import sys

import numpy as np
from scipy.stats import norm

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "results_asymptotics.json")

import cp_core_v2 as C

ALPHA = 0.05
REPS = 4000
D_FIXED = 0.25

CONFIGS = [
    (200, 100, 0.30, 0.10),
    (800, 400, 0.30, 0.10),
    (3200, 1600, 0.30, 0.10),
    (200, 100, 0.10, 0.10),
    (800, 400, 0.10, 0.10),
    (3200, 1600, 0.10, 0.10),
    (800, 400, 0.05, 0.25),
]


def cp4_delta(z, k, m):
    """Four-tail CP interval for theta, scaled to Delta = D * theta."""
    kk = min(k, m)
    a_plus = int(np.sum(z == 1))
    a_minus = int(np.sum(z == -1))
    lo, hi = C.interval(a_plus, a_minus, kk, C.A4)
    return D_FIXED * lo, D_FIXED * hi


def wald_delta(z, k, m, sigma_known=None):
    kk = min(k, m)
    mid = D_FIXED * float(np.mean(z))
    fpc = math.sqrt(max(0.0, 1.0 - kk / m))
    if sigma_known is None:
        if kk < 2:
            return -D_FIXED, D_FIXED
        s = float(np.std(z, ddof=1))
    else:
        s = sigma_known
    half = norm.ppf(1 - ALPHA / 2) * D_FIXED * s / math.sqrt(kk) * fpc
    return mid - half, mid + half


def run(m, k, p_minus, p_plus, reps=REPS, seed=0):
    rng = np.random.default_rng(seed)
    p_zero = 1.0 - p_minus - p_plus
    pop = rng.choice([-1, 0, 1], size=m, p=[p_minus, p_zero, p_plus]).astype(np.int8)
    theta_pop = float(np.mean(pop))
    delta_true = D_FIXED * theta_pop

    s_plus = math.sqrt(p_plus * (1 - p_plus))
    s_minus = math.sqrt(p_minus * (1 - p_minus))
    sigma = math.sqrt(p_plus + p_minus - (p_plus - p_minus) ** 2)
    c_pred = (float(norm.ppf(1 - ALPHA / 4) / norm.ppf(1 - ALPHA / 2)) * (s_plus + s_minus) / sigma / math.sqrt(max(1e-12, 1.0 - k / m)))

    cov = {"cp4": 0, "wald": 0, "oracle": 0}
    wid = {"cp4": [], "wald": [], "oracle": []}

    for _ in range(reps):
        z = pop[rng.choice(m, size=min(k, m), replace=False)]

        lo, hi = cp4_delta(z, k, m)
        cov["cp4"] += int(lo <= delta_true <= hi)
        wid["cp4"].append(hi - lo)

        lo, hi = wald_delta(z, k, m)
        cov["wald"] += int(lo <= delta_true <= hi)
        wid["wald"].append(hi - lo)

        lo, hi = wald_delta(z, k, m, sigma_known=sigma)
        cov["oracle"] += int(lo <= delta_true <= hi)
        wid["oracle"].append(hi - lo)

    row = {
        "m": m, "k": k, "p_minus": p_minus, "p_plus": p_plus,
        "delta_true": delta_true, "sigma": sigma,
        "predicted_constant_c": c_pred, "reps": reps,
        "coverage": {key: cov[key] / reps for key in cov},
        "mean_width": {key: float(np.mean(wid[key])) for key in wid},
        "sqrt_k_width": {key: float(np.mean(wid[key]) * math.sqrt(min(k, m)))
                         for key in wid},
        "observed_ratio_cp4_over_oracle": float(np.mean(wid["cp4"]) / np.mean(wid["oracle"])),
    }
    return row


def main():
    rows = []
    for i, (m, k, pm, pp) in enumerate(CONFIGS):
        r = run(m, k, pm, pp, seed=2000 + i)
        rows.append(r)
        print("m=%5d k=%5d p=(%.2f,%.2f)  cov cp4=%.4f wald=%.4f oracle=%.4f  "
              "ratio=%.4f (predicted %.4f)"
              % (m, k, pm, pp, r["coverage"]["cp4"], r["coverage"]["wald"],
                 r["coverage"]["oracle"], r["observed_ratio_cp4_over_oracle"],
                 r["predicted_constant_c"]))

    report = {
        "alpha": ALPHA, "reps": REPS, "D": D_FIXED,
        "z_quarter_over_z_half": float(norm.ppf(1 - ALPHA / 4) / norm.ppf(1 - ALPHA / 2)),
        "rows": rows,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("")
    print("z_{1-a/4}/z_{1-a/2} = %.4f" % report["z_quarter_over_z_half"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
