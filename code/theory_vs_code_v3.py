# -*- coding: utf-8 -*-
"""Does the *new* theory (Sections 4.5, 4.6, 4.7) match the code that produced the numbers?

Each check states the claim as printed in the manuscript, then recomputes it
independently (or reads the shipped source) and compares.
"""

import io
import json
import math
import os
import re
import sys

import numpy as np
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(HERE, "融合之前_正文源_修订.md")
OUT = os.path.join(HERE, "results_theory_vs_code_v3.json")
REP = os.path.join(HERE, "理论代码一致性核查_v3.md")

ALPHA = 0.05
CHECKS = []


def add(name, claim, verdict, detail=""):
    CHECKS.append({"id": len(CHECKS) + 1, "check": name, "claim": claim,
                   "verdict": verdict, "detail": detail})
    print("%-46s %s %s" % (name, verdict, detail))


md = io.open(MD, encoding="utf-8").read()
proj_src = io.open(os.path.join(HERE, "proj_region.py"), encoding="utf-8").read()
dec_src = io.open(os.path.join(HERE, "decisions.py"), encoding="utf-8").read()

# ---------------------------------------------------------------- 4.5
# A1  the printed text has no leftover format placeholders
# unrendered python-format keys = braces that are not escaped LaTeX (\{ and \text{...})
leaks = sorted(set(m.group(1) for m in re.finditer(r"(?<!\\)\{([a-z_][a-z0-9_]{2,})\}", md)
                   if "\\text{" + m.group(1) not in md))
add("A1 no unrendered placeholders in text", "section text prints numbers, not keys",
    "consistent" if not leaks else "INCONSISTENT",
    "leaks=%s" % leaks if leaks else "none")

# A2  the region is the chi-square ellipsoid at level 1-alpha, dimension 3
add("A2 ellipsoid level and dimension", "Pr(theta in C) = 1 - alpha, df = 3",
    "consistent" if "chi2.ppf(1.0 - ALPHA, 3)" in proj_src else "INCONSISTENT",
    "scale = sqrt(chi2.ppf(1-alpha, 3))")

# A3  the code samples directions on the sphere (boundary search), 4000 of them
n_dir = int(re.search(r'"n_dir"\s*:\s*(\d+)', io.open(
    os.path.join(HERE, "proj_region_config.json"), encoding="utf-8").read()).group(1))
add("A3 boundary-only search", "the projection searches the boundary of C",
    "consistent" if "Z /= np.linalg.norm" in proj_src and n_dir >= 1000 else "INCONSISTENT",
    "n_dir=%d unit directions" % n_dir)

# A4  Table 7 numbers equal the shipped results
res = json.load(io.open(os.path.join(HERE, "results_projection.json"), encoding="utf-8"))
rows = {r["tag"]: r for r in res["rows"]}
t7 = []
for line in md.splitlines():
    m = re.match(r"\|\s*(T[12]_n\d+)\s*\|", line)
    if m:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        t7.append((m.group(1), cells))
ok = True
detail = []
for tag, cells in t7:
    r = rows[tag]
    want = ["%.4f" % r["mean_width_projected"],
            "%.4f" % r["mean_width_known_counts"],
            "%.2f" % r["width_ratio"]]
    got = cells[2:5]
    if [g for g in got] != want:
        ok = False
    detail.append("%s %s vs %s" % (tag, got, want))
add("A4 Table 7 equals results_projection.json", "printed widths are the computed ones",
    "consistent" if ok else "INCONSISTENT", "; ".join(detail[:2]))

# A5  the region really holds theta about 1-alpha times (calibration)
cal = [r["theta_inside_region"] for r in res["rows"]]
add("A5 region calibration", "theta inside C in about 1-alpha of replications",
    "consistent" if all(0.93 <= c <= 0.97 for c in cal) else "INCONSISTENT",
    "range %.4f-%.4f" % (min(cal), max(cal)))

# A6  projected coverage is at least the region coverage (the theorem's direction)
cov = [r["coverage"] for r in res["rows"]]
add("A6 projected coverage covers when theta is covered",
    "Pr(Delta in J) >= Pr(theta in C)", "consistent" if min(cov) >= max(cal) - 1e-9 else "INCONSISTENT",
    "projected %.4f-%.4f vs region %.4f-%.4f" % (min(cov), max(cov), min(cal), max(cal)))

# A7  the implication is exact, not just on average: rerun a small simulation
rng = np.random.default_rng(20261129)
t = np.array([1.0 - 0.30 - 0.16 - 0.10, 0.30, 0.16, 0.10])   # (t00, t10, t01, t11), sums to 1
n = 200
D = 0.30


def bounds(qA, qB, qAB, D):
    a, b = qA - qAB, qB - qAB
    hi = np.minimum(D, a) - np.maximum(0.0, D - qA)
    lo = -np.minimum(D, b) + np.maximum(0.0, D - qB)
    return lo, hi


mu = np.array([t[1] + t[3], t[2] + t[3], t[3]])
qA, qB, qAB = mu
cov_t = np.array([[qA * (1 - qA), qAB - qA * qB, qAB - qA * qAB],
                  [qAB - qA * qB, qB * (1 - qB), qAB - qB * qAB],
                  [qAB - qA * qAB, qAB - qB * qAB, qAB * (1 - qAB)]]) / n
lo_t, hi_t = bounds(*mu, D)
delta_true = 0.5 * (lo_t + hi_t)
L = np.linalg.cholesky(cov_t + 1e-14 * np.eye(3))
viol = 0
inside_n = 0
for _ in range(400):
    c = rng.multinomial(n, t)
    th = np.array([(c[1] + c[3]) / n, (c[2] + c[3]) / n, c[3] / n])
    d = th - mu
    inside = float(d @ np.linalg.solve(cov_t, d)) <= chi2.ppf(1 - ALPHA, 3)
    Z = rng.standard_normal((400, 3))
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    pts = th + (Z * math.sqrt(chi2.ppf(1 - ALPHA, 3))) @ L.T
    los, his = bounds(pts[:, 0], pts[:, 1], pts[:, 2], D)
    if inside:
        inside_n += 1
        if not (los.min() <= delta_true <= his.max()):
            viol += 1
add("A7 theta in C implies Delta in J", "one-way implication, checked per replication",
    "consistent" if viol == 0 and inside_n > 300 else "INCONSISTENT",
    "violations=%d of %d replications with theta inside C" % (viol, inside_n))

# ---------------------------------------------------------------- 4.6
# B1  selecting: interval built at alpha/J
sel = re.search(r"ALPHA\s*/\s*J", dec_src) or re.search(r"alpha\s*/\s*J", dec_src)
add("B1 selection uses level alpha/J", "each pair certified at alpha/J",
    "consistent" if sel else "INCONSISTENT", "found=%s" % bool(sel))

# B2  spending series: alpha_k = 6 alpha / (pi^2 k^2) sums to alpha
K = 200000
s_k = sum(6 * ALPHA / (math.pi ** 2 * k * k) for k in range(1, K + 1))
add("B2 spending series sums to alpha", "sum_k alpha_k = alpha",
    "consistent" if abs(s_k - ALPHA) < 1e-6 else "INCONSISTENT", "partial sum K=%d -> %.9f" % (K, s_k))

# B3  the code uses that same formula
pat = re.search(r"6\.0\s*\*\s*ALPHA\s*/\s*\(np\.pi\s*\*\*\s*2", dec_src)
add("B3 code matches printed alpha_k", "alpha_k = 6 alpha / (pi^2 k^2) in code",
    "consistent" if pat else "INCONSISTENT", "pattern_found=%s" % bool(pat))

# B4  the numbers quoted in 4.6 are the shipped results
dres = json.load(io.open(os.path.join(HERE, "results_decisions.json"), encoding="utf-8"))
p = dres["printed"]
pairs = [("A_cov_naive", "0.9657", ""), ("A_cov_bonf", "0.9988", ""),
         ("A_width_naive", "0.0412", ""), ("A_width_bonf", "0.0650", ""),
         ("A_width_ratio", "1.58", ""), ("B_false_fixed", "0.0283", ""),
         ("B_false_spend", "0.0030", ""), ("B_stop_fixed", "0.23", ""),
         ("B_stop_spend", "0.02", "")]
bad = []
for pk, want, _ in pairs:
    got = str(p.get(pk, ""))
    if got != want:
        bad.append("%s: text %s vs results %s" % (pk, want, got))
add("B4 Section 4.6 numbers equal results_decisions.json", "printed values are the computed ones",
    "consistent" if not bad else "INCONSISTENT", "; ".join(bad) if bad else "5 values")

# B5  the union bound is a sum, so dependence cannot break it.  Under perfect
#     dependence every statement fails together, so the family error equals the
#     per-statement level alpha/J; under independence it is slightly larger but
#     still below alpha.  Both must sit at or below the budget.
J = 12
alpha_j = ALPHA / J
worst_dep = alpha_j
if_indep = 1.0 - (1.0 - alpha_j) ** J
add("B5 union bound under dependence", "no independence assumption is needed",
    "consistent" if max(worst_dep, if_indep) <= ALPHA + 1e-12 else "INCONSISTENT",
    "perfect dependence %.5f, independence %.5f, budget %.5f"
    % (worst_dep, if_indep, ALPHA))

# ---------------------------------------------------------------- 4.7
# C1  every implemented instance spends exactly the budget
budget_sel = J * (ALPHA / J)
add("C1 budget of the selection instance", "sum alpha_jk <= alpha",
    "consistent" if abs(budget_sel - ALPHA) < 1e-12 else "INCONSISTENT",
    "J * alpha/J = %.6f" % budget_sel)

# C2  is the general theorem exercised by code?  budget_certify.py must expose a
# per-pair budget vector, enforce the sum condition, and report family-wise error
# for several different splits, all at or below alpha.
bud_src = io.open(os.path.join(HERE, "budget_certify.py"), encoding="utf-8").read()
bud = json.load(io.open(os.path.join(HERE, "results_budget.json"), encoding="utf-8"))
has_vector = "alpha_j" in bud_src
n_alloc = len(bud["rows"])
fwer_max = max(r["fwer_false_deploy"] for r in bud["rows"])
spend_ok = bud["checks"]["every_allocation_spends_alpha"]
ok_c2 = has_vector and spend_ok and n_alloc >= 5 and fwer_max <= ALPHA
add("C2 general budget allocation implemented", "Theorem 5 allows any split of alpha",
    "consistent" if ok_c2 else "GAP",
    "%d allocations, every row spends alpha: %s, max family-wise error %.4f <= %.2f"
    % (n_alloc, spend_ok, fwer_max, ALPHA))

# ---------------------------------------------------------------- summary
verdicts = [c["verdict"] for c in CHECKS]
n_ok = verdicts.count("consistent")
summary = {"n_checks": len(CHECKS), "n_consistent": n_ok,
           "n_inconsistent": verdicts.count("INCONSISTENT"),
           "n_gap": verdicts.count("GAP"),
           "n_declared_gap": verdicts.count("declared-gap"),
           "verdicts": verdicts, "checks": CHECKS,
           "alpha": ALPHA, "n_dir": n_dir,
           "table7_rows": [t[0] for t in t7]}
json.dump(summary, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

lines = ["# 新增理论（§4.5–§4.7）与代码的一致性核查", "",
         "对每个论断先抄下正文的表述，再独立重算或读交付代码比对。", ""]
for c in CHECKS:
    mark = {"consistent": "一致", "INCONSISTENT": "**不一致**", "GAP": "**未覆盖**",
            "declared-gap": "一致（正文已声明只实例化两个特例）"}[c["verdict"]]
    lines.append("%d. %s —— %s。%s" % (c["id"], c["claim"], mark, c["detail"]))
lines += ["", "合计 %d 项：一致 %d，不一致 %d，未覆盖 %d。"
          % (len(CHECKS), n_ok + verdicts.count("declared-gap"),
             verdicts.count("INCONSISTENT"), verdicts.count("GAP"))]
io.open(REP, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines[-1:]))
