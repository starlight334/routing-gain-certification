"""Theory-vs-code check, version 2: four-tail budget (alpha/4) and census exact points.

Re-runs the identification chain and the CP chain against cp_core_v2.py, which is
the code that produced the numbers now printed in the paper. The earlier check
(theory_vs_code.py, run_cb9b16fb0948) was written against cp_core.py, which used a
two-tail alpha/2 allocation, so it no longer describes the shipped rule.

Outputs:
  results_theory_vs_code_v2.json
  理论代码一致性核查_v2.md
"""
import importlib.util
import io
import json
import os
import sys

import numpy as np
from scipy.special import betaincinv

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = r"C:\Users\16948\Documents\医学教育"
AUD = os.path.join(ROOT, "audit_before_fusion_20261126")
REV = os.path.join(AUD, "revision")
DATA = os.path.join(AUD, "inputs", "实验数据")
CKPT = os.path.join(ROOT, "histotutor", "checkpoints")

sys.path.insert(0, REV)
import theory_vs_code as tv  # noqa: E402  (data loaders and identification helpers)

ALPHA = 0.05
A4 = ALPHA / 4.0
TOL = 1e-9
checks = []


def rec(name, doc, code, expected, observed, ok, note=""):
    checks.append({"check": name, "doc": doc, "code": code, "expected": expected,
                   "observed": observed,
                   "verdict": "consistent" if ok else "INCONSISTENT", "note": note})


def cp_lo_raw(a, k, alpha):
    return float(betaincinv(a, k - a + 1, alpha))


def cp_hi_raw(a, k, alpha):
    return float(betaincinv(a + 1, k - a, 1.0 - alpha))


def cp_lo(a, k, alpha):
    if a <= 0:
        return 0.0
    return cp_lo_raw(a, k, alpha)


def cp_hi(a, k, alpha):
    if a >= k:
        return 1.0
    return cp_hi_raw(a, k, alpha)


def printed_interval(ap, am, k, alpha):
    """Eq. (14) and its upper counterpart, at one tail budget alpha."""
    return (cp_lo(ap, k, alpha) - cp_hi(am, k, alpha),
            cp_hi(ap, k, alpha) - cp_lo(am, k, alpha))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    sharp = json.load(io.open(os.path.join(DATA, "36个模型对的锐识别区间.json"), encoding="utf-8"))
    zero = json.load(io.open(os.path.join(DATA, "零新增标签的部署拒绝补充审计表.json"), encoding="utf-8"))
    lad = json.load(io.open(os.path.join(REV, "results_ladder_cp_v2.json"), encoding="utf-8"))
    stress = json.load(io.open(os.path.join(REV, "results_stress_cp_v2.json"), encoding="utf-8"))
    cpv2 = load_module(os.path.join(REV, "cp_core_v2.py"), "cp_core_v2")

    R = tv.recompute()
    S = {(c["domain"], c["a"], c["b"]): c for c in sharp["cells"]}

    # ---------- A. counts and switch set (unchanged by the CP revision) ----------
    dmax = {k: 0.0 for k in ("qA", "qB", "qAB", "D", "delta")}
    for key, r in R.items():
        c = S[key]
        for k in dmax:
            dmax[k] = max(dmax[k], abs(r[k] - c[k]))
    rec("Eq.(13) counts", "L478: D=m/n, q_A, q_B, q_AB from the cohort",
        "sharp_interval_v2.py:125-128", "identical",
        {"max_abs_diff": max(dmax.values()), "n_cells": len(R)},
        max(dmax.values()) < 1e-12 and len(R) == 36)

    # ---------- B. feasibility ----------
    viol = 0
    slack = []
    for r in R.values():
        qA, qB, qAB, D = r["qA"], r["qB"], r["qAB"], r["D"]
        viol += int(qA + qB - qAB > 1 + TOL)
        viol += int(qAB > min(qA, qB) + TOL)
        viol += int(qAB < max(0.0, qA + qB - 1) - TOL)
        viol += int(D > qA + qB - qAB + TOL)
        slack.append(qA + qB - qAB - D)
    rec("Thm 1 feasibility", "L122: four conditions", "sharp_interval_v2.py implied by counts",
        {"violations": 0}, {"violations": viol, "min_slack": min(slack)}, viol == 0)

    # ---------- C. closed form vs sealed, and vs independent LP ----------
    dcf, dlp, bad_cells = 0.0, 0.0, 0
    for key, r in R.items():
        c = S[key]
        lo, hi = tv.closed_form(r["qA"], r["qB"], r["qAB"], r["D"])
        dcf = max(dcf, abs(lo - c["sharp_lo"]), abs(hi - c["sharp_hi"]))
        a, b = r["qA"] - r["qAB"], r["qB"] - r["qAB"]
        llo, lhi = tv.lp_interval(a, b, r["qAB"], r["D"])
        gap = max(abs(llo - lo), abs(lhi - hi))
        dlp = max(dlp, gap)
        bad_cells += int(gap > 1e-12)
    rec("closed form vs sealed", "L124-126: eqs. (10),(11)",
        "sharp_interval_v2.py:155-160", "identical", {"max_abs_diff": dcf}, dcf < 1e-12)
    rec("closed form vs LP", "L484: 'closed form and LP agree in all 36 cells'",
        "sharp_interval_v2.py:86-96", {"mismatches": 0},
        {"max_abs_diff": dlp, "mismatches": bad_cells}, bad_cells == 0)

    # ---------- D. Appendix A attainability ----------
    worst_res, worst_nonneg = 0.0, 1.0
    for key, r in R.items():
        for sign in (1, -1):
            _, nonneg, resid, _ = tv.construct(r["qA"], r["qB"], r["qAB"], r["D"], sign)
            worst_res = max(worst_res, resid)
            worst_nonneg = min(worst_nonneg, nonneg)
    rec("Appendix A construction", "L486: explicit table, re-marginalised",
        "sharp_interval_v2.py:99-150", {"residual < 1e-12"},
        {"max_residual": worst_res, "min_cell_mass": worst_nonneg},
        worst_res < 1e-12 and worst_nonneg >= -1e-12)

    # ---------- E. strictly inside [-D, D] ----------
    n_strict, n_equal = 0, 0
    for key, r in R.items():
        c = S[key]
        w, two = c["width_sharp"], 2.0 * r["D"]
        n_strict += int(w < two - 1e-12)
        n_equal += int(abs(w - two) <= 1e-12)
    rec("strictly inside [-D,D]", "L180: 'strictly inside in every cell'",
        "sharp_interval_v2.py width_sharp vs 2D", {"strict": 36, "equal": 0},
        {"strict": n_strict, "equal": n_equal, "cells": len(R)},
        n_strict == 36 and n_equal == 0)

    # ---------- F. small-switch regime ----------
    n_small, n_id = 0, 0
    for key, r in R.items():
        qA, qB, qAB, D = r["qA"], r["qB"], r["qAB"], r["D"]
        if D <= qA + TOL and D <= qB + TOL:
            n_small += 1
            a, b = qA - qAB, qB - qAB
            lo, hi = tv.closed_form(qA, qB, qAB, D)
            n_id += int(abs((hi - lo) - (min(D, a) + min(D, b))) < 1e-12)
    rec("small-switch regime", "L150: 12 of the 36 cells; width identity",
        "sharp_interval_v2.py common_regime", {"cells": 12, "width_identity": 12},
        {"cells": n_small, "width_identity": n_id}, n_small == 12 and n_id == 12)

    # ---------- G. decision rule ----------
    Z = {(c["domain"], c["a"], c["b"]): c for c in zero["cells"]}
    taus = ["0", "0.01", "0.02", "0.05", "0.1"]
    n_cmp, n_bad = 0, 0
    for key, c in Z.items():
        s = S[key]
        lo, hi = s["sharp_lo"], s["sharp_hi"]
        for t in taus:
            tau = float(t)
            act = "deploy" if lo >= tau else ("reject" if hi < tau else "audit")
            n_cmp += 1
            n_bad += int(act != c["action"][t])
    rec("decision rule", "L252-256: deploy if lo>=tau, reject if hi<tau, else audit",
        "cert_first_routing.py:113-121", {"mismatches": 0},
        {"comparisons": n_cmp, "mismatches": n_bad}, n_bad == 0)

    # ---------- H. four tails: printed formula vs shipped code ----------
    n_cmp, n_bad, worst = 0, 0, 0.0
    for k in (25, 50, 100, 200):
        for ap in range(0, k + 1, max(1, k // 9)):
            for am in range(0, k + 1, max(1, k // 9)):
                lo_a, hi_a = printed_interval(ap, am, k, A4)
                lo_b, hi_b = cpv2.interval(ap, am, k, A4)
                n_cmp += 1
                dev = max(abs(lo_a - lo_b), abs(hi_a - hi_b))
                worst = max(worst, dev)
                n_bad += int(dev > 1e-12)
    rec("eq.(14) at alpha/4 = shipped code", "L492-496: four tails, alpha/4 each",
        "cp_core_v2.py:68-72", {"mismatches": 0},
        {"comparisons": n_cmp, "mismatches": n_bad, "max_abs_diff": worst}, n_bad == 0)

    # the test must be able to detect the old allocation
    lo_old, hi_old = printed_interval(500, 100, 1000, ALPHA / 2.0)
    lo_new, hi_new = printed_interval(500, 100, 1000, A4)
    rec("detects the two-tail rule", "old allocation would fail this check",
        "cp_core_v2.py A4 vs ALPHA/2", {"wider_under_alpha4": True},
        {"width_alpha4": hi_new - lo_new, "width_alpha2": hi_old - lo_old},
        (hi_new - lo_new) > (hi_old - lo_old) + 1e-9)

    # ---------- I. four budgets sum to alpha ----------
    rec("tail budget", "L494: 'the four error budgets add to alpha'",
        "cp_core_v2.py:51 A4=ALPHA/4", {"sum": ALPHA},
        {"per_tail": A4, "sum_of_four": 4.0 * A4}, abs(4.0 * A4 - ALPHA) < 1e-15)

    # ---------- J. census returns the exact point ----------
    n_census_ok, n_census = 0, 0
    for row in lad["rows"]:
        if row["rule"] != "cp4":
            continue
        n_census += 1
    zero_eq = all(abs(r["zero_width_share"] - r["census_share"]) < 1e-12
                  for r in lad["rows"] if r["rule"] == "cp4")
    rec("census is the only point draw", "Table 3 note: zero width only at census",
        "cp_core_v2.py:122-131", {"zero_share == census_share": True},
        {"budgets": n_census, "identical": zero_eq,
         "census_share": [r["census_share"] for r in lad["rows"] if r["rule"] == "cp4"]},
        zero_eq)

    # ---------- K. realised two-sided coverage ----------
    worst_cov = min(r["coverage_two_sided"] for r in lad["rows"] if r["rule"] == "cp4")
    rec("two-sided coverage", "Table 3: nominal 95%, four tails",
        "cp_core_v2.py ladder()", {"min_coverage >= 0.95"},
        {"min_coverage": worst_cov}, worst_cov >= 0.95)

    # ---------- L. the new rule is not narrower than the old one ----------
    w4 = {r["k"]: r["mean_width"] for r in lad["rows"] if r["rule"] == "cp4"}
    w2 = {r["k"]: r["mean_width"] for r in lad["rows"] if r["rule"] == "cp2s"}
    wider = all(w4[k] > w2[k] for k in w4)
    rec("cost of the fourth tail", "§18: width grows 13-14%",
        "cp_core_v2.py cp4 vs cp2s", {"cp4 wider at every budget": True},
        {"ratio": {k: w4[k] / w2[k] for k in w4}}, wider)

    # ---------- M. actions partition under the new rule ----------
    dev = 0.0
    for row in stress["grid"]:
        dev = max(dev, abs(row["deploy_rate"] + row["reject_rate"] + row["audit_rate"] - 1.0))
    rec("actions partition", "L252-256: three actions, no residual",
        "cp_core_v2.py stress()", {"max_deviation": 0.0},
        {"max_deviation": dev, "rows": len(stress["grid"])}, dev < 1e-12)

    # ---------- N. false certification stays at zero ----------
    fdep = max(row["false_deploy_rate"] for row in stress["grid"] if row["tau"] == 0.02)
    rec("false certification at tau=0.02", "§5.3: 0.000000 at every budget",
        "cp_core_v2.py stress()", {"max": 0.0}, {"max": fdep}, fdep <= 1e-12)

    # ---------- O. the printed equation matches the tail budget in the code ----------
    md_path = os.path.join(REV, "融合之前_正文源_修订.md")
    with io.open(md_path, encoding="utf-8") as f:
        md = f.read()
    eq14 = [ln for ln in md.split("\n") if "(14)" in ln and "Δ_lo" in ln]
    n_eq14 = len(eq14)
    eq_has_a4 = bool(eq14) and ("α/4" in eq14[0])
    eq_has_a2 = bool(eq14) and ("α/2" in eq14[0])
    intro = "A Clopper–Pearson one-sided bound at level $α/4$" in md
    tail = "hence a tail budget of 0.0125" in md
    rec("eq.(14) printed with alpha/4", "L508-512: four tails, alpha/4 each",
        "cp_core_v2.py:51 A4=ALPHA/4",
        {"one equation": True, "alpha/4 in eq": True, "alpha/2 absent": True,
         "intro says alpha/4": True, "tail budget stated": True},
        {"n_eq14": n_eq14, "eq_has_alpha4": eq_has_a4, "eq_has_alpha2": eq_has_a2,
         "intro_alpha4": intro, "tail_budget_stated": tail},
        n_eq14 == 1 and eq_has_a4 and not eq_has_a2 and intro and tail)

    ok = sum(1 for c in checks if c["verdict"] == "consistent")
    bad = [c for c in checks if c["verdict"] != "consistent"]
    out = {"n_checks": len(checks), "n_consistent": ok, "n_inconsistent": len(bad),
           "alpha": ALPHA, "tail_budget": A4, "checks": checks,
           "scope_note": "identification chain re-run; CP chain re-run against "
                         "cp_core_v2.py (four tails, census exact). Appendix A "
                         "construction and the LP comparison are re-executed here, "
                         "not copied from the earlier receipt."}
    def _fallback(o):
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, float) or isinstance(o, bool):
            return o
        return repr(o)

    with io.open(os.path.join(REV, "results_theory_vs_code_v2.json"), "w",
                 encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=_fallback)

    lines = ["# 理论—代码一致性核查（v2：四尾预算）", "",
             "对照代码：`sharp_interval_v2.py`、`cp_core_v2.py`、`cert_first_routing.py`。",
             "本次为 %d 项，%d 项一致，%d 项不一致。" % (len(checks), ok, len(bad)), "",
             "| 检查 | 论文位置 | 代码位置 | 结果 |", "|---|---|---|---|"]
    for c in checks:
        lines.append("| %s | %s | %s | %s |" % (c["check"], c["doc"], c["code"], c["verdict"]))
    with io.open(os.path.join(REV, "理论代码一致性核查_v2.md"), "w",
                 encoding="utf-8", newline="") as f:
        f.write("\n".join(lines) + "\n")

    print(json.dumps({"n_checks": len(checks), "consistent": ok,
                      "inconsistent": len(bad),
                      "bad": [c["check"] for c in bad]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
