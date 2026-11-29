# -*- coding: utf-8 -*-
"""Section 4.6: three routes that break the single-pair guarantee.

Regime A  selection: pick the pair with the largest point estimate, then certify
          the same labels.  A per-pair 95% interval does not control the error of
          the pair that was selected; a Bonferroni level alpha/J does.
Regime B  simultaneity: report all J pairs at once; same Bonferroni correction,
          and we report what it costs in width.
Regime C  stopping: labels arrive in batches and the rule may stop at any batch.
          A fixed-level interval is not anytime valid; spending alpha_k =
          6*alpha/(pi^2 k^2) keeps the total error at alpha (Robbins-type series).
"""

import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp_core_v2 as cp2  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

REV = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REV, "results_decisions.json")
CFG = os.path.join(REV, "decisions_config.json")

with io.open(CFG, encoding="utf-8") as _f:
    C = json.load(_f)

ALPHA = float(C["alpha"])
REPS = int(C["reps"])
SEED = int(C["seed"])
D = float(C["D"])
TAU = float(C["tau"])
J = int(C["n_pairs"])
K_PER_PAIR = int(C["k_per_pair"])
BATCHES = [int(b) for b in C["batches"]]
DELTAS = [float(x) for x in C["true_deltas"]]
SEQ_DELTA = float(C["seq_delta"])


def draw(rng, k, p_minus, p_plus):
    z = rng.choice(3, size=k, p=[1.0 - p_minus - p_plus, p_minus, p_plus])
    return int((z == 2).sum()), int((z == 1).sum())


def probs_for(delta):
    """Split a total switch share evenly and put delta into the difference."""
    share = 0.5
    p_plus = 0.5 * (share + delta / D)
    p_minus = share - p_plus
    return max(p_minus, 0.0), max(p_plus, 0.0)


def ci(ap, am, k, alpha):
    lo, hi = cp2.interval(ap, am, k, alpha)
    return D * lo, D * hi


def regime_a(rng):
    truth = np.array(DELTAS, dtype=float)
    prs = [probs_for(d) for d in truth]
    fail_naive = fail_bonf = 0
    cov_naive = cov_bonf = 0
    w_naive = w_bonf = 0.0
    for _ in range(REPS):
        pts, los_n, los_b, his_n, his_b = [], [], [], [], []
        for (pm, pp) in prs:
            ap, am = draw(rng, K_PER_PAIR, pm, pp)
            pts.append(D * (ap - am) / K_PER_PAIR)
            lo, hi = ci(ap, am, K_PER_PAIR, ALPHA)
            los_n.append(lo)
            his_n.append(hi)
            lo, hi = ci(ap, am, K_PER_PAIR, ALPHA / J)
            los_b.append(lo)
            his_b.append(hi)
        sel = int(np.argmax(pts))
        if los_n[sel] >= TAU and truth[sel] < TAU:
            fail_naive += 1
        if los_b[sel] >= TAU and truth[sel] < TAU:
            fail_bonf += 1
        if los_n[sel] <= truth[sel] <= his_n[sel]:
            cov_naive += 1
        if los_b[sel] <= truth[sel] <= his_b[sel]:
            cov_bonf += 1
        w_naive += his_n[sel] - los_n[sel]
        w_bonf += his_b[sel] - los_b[sel]
    return {
        "reps": REPS, "J": J, "k": K_PER_PAIR, "tau": TAU,
        "false_deploy_naive": fail_naive / float(REPS),
        "false_deploy_bonferroni": fail_bonf / float(REPS),
        "coverage_selected_naive": cov_naive / float(REPS),
        "coverage_selected_bonferroni": cov_bonf / float(REPS),
        "mean_width_naive": w_naive / REPS,
        "mean_width_bonferroni": w_bonf / REPS,
        "width_ratio": (w_bonf / REPS) / (w_naive / REPS),
    }


def regime_b(rng):
    pm, pp = probs_for(SEQ_DELTA)
    fail_fixed = fail_spend = 0
    stops_fixed, stops_spend = [], []
    for _ in range(REPS):
        stopped_f = stopped_s = False
        for idx, k in enumerate(BATCHES):
            ap, am = draw(rng, k, pm, pp)
            if not stopped_f:
                lo, hi = ci(ap, am, k, ALPHA)
                if lo >= TAU:
                    stopped_f = True
                    if SEQ_DELTA < TAU:
                        fail_fixed += 1
                    stops_fixed.append(idx + 1)
                elif hi < TAU:
                    stopped_f = True
                    stops_fixed.append(idx + 1)
            if not stopped_s:
                alpha_k = 6.0 * ALPHA / (np.pi ** 2 * (idx + 1) ** 2)
                lo, hi = ci(ap, am, k, alpha_k)
                if lo >= TAU:
                    stopped_s = True
                    if SEQ_DELTA < TAU:
                        fail_spend += 1
                    stops_spend.append(idx + 1)
                elif hi < TAU:
                    stopped_s = True
                    stops_spend.append(idx + 1)
    return {
        "reps": REPS, "batches": BATCHES, "delta": SEQ_DELTA, "tau": TAU,
        "seq_false_deploy_fixed": fail_fixed / float(REPS),
        "seq_false_deploy_spending": fail_spend / float(REPS),
        "mean_stop_batch_fixed": float(np.mean(stops_fixed)) if stops_fixed else None,
        "mean_stop_batch_spending": float(np.mean(stops_spend)) if stops_spend else None,
        "stop_rate_fixed": len(stops_fixed) / float(REPS),
        "stop_rate_spending": len(stops_spend) / float(REPS),
    }


def main():
    rng = np.random.default_rng(SEED)
    a = regime_a(rng)
    b = regime_b(rng)
    printed = {
        "A_false_naive": "%.4f" % a["false_deploy_naive"],
        "A_false_bonf": "%.4f" % a["false_deploy_bonferroni"],
        "A_cov_naive": "%.4f" % a["coverage_selected_naive"],
        "A_cov_bonf": "%.4f" % a["coverage_selected_bonferroni"],
        "A_width_naive": "%.4f" % a["mean_width_naive"],
        "A_width_bonf": "%.4f" % a["mean_width_bonferroni"],
        "A_width_ratio": "%.2f" % a["width_ratio"],
        "B_false_fixed": "%.4f" % b["seq_false_deploy_fixed"],
        "B_false_spend": "%.4f" % b["seq_false_deploy_spending"],
        "B_stop_fixed": "%.2f" % b["stop_rate_fixed"],
        "B_stop_spend": "%.2f" % b["stop_rate_spending"],
    }
    checks = {
        "alpha": ALPHA, "reps": REPS, "D": D, "tau": TAU, "J": J,
        "bonf_at_or_below_alpha": a["false_deploy_bonferroni"] <= ALPHA,
        "spend_at_or_below_alpha": b["seq_false_deploy_spending"] <= ALPHA,
        "selected_cov_naive_below_nominal": a["coverage_selected_naive"] < 1.0 - ALPHA,
        "selected_cov_bonf_above_naive": a["coverage_selected_bonferroni"] > a["coverage_selected_naive"],
        "fixed_above_spend": b["seq_false_deploy_fixed"] > b["seq_false_deploy_spending"],
    }
    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump({"regime_a": a, "regime_b": b, "printed": printed,
                   "checks": checks}, f, ensure_ascii=False, indent=1)
    print(json.dumps(printed, ensure_ascii=False))
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
