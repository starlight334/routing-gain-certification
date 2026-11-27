# -*- coding: utf-8 -*-
"""把正文的结论性陈述与已封存/已回执的实验数据逐条比对。

每条结论给 PASS / FAIL / QUALIFY + 支撑数字。数字只从文件里读，不凭记忆填。
输出 results_conclusions_vs_data.json（供 prov_claim 引用）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / "audit_before_fusion_20261126" / "revision"
DATA = ROOT / "audit_before_fusion_20261126" / "inputs" / "实验数据"
CK = ROOT / "histotutor" / "checkpoints"

Z95 = 1.959963984540054


def load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


zero = load(DATA / "零新增标签的部署拒绝补充审计表.json")
sharp = load(DATA / "36个模型对的锐识别区间.json")
ladder = load(DATA / "假设信息阶梯的宽度与覆盖.json")
sens = load(DATA / "置信度定义敏感性实验.json")
ladder_realized = load(REV / "results_ladder_realized.json")
ladder_cp = load(REV / "results_ladder_cp.json")
stress_cp = load(REV / "results_stress_cp.json")
sel_cp = load(REV / "results_selection_pair_cp.json")
panel_b = load(REV / "results_panel_b.json")
floorj = load(REV / "results_label_floor.json")
l3l2 = load(REV / "results_l3_vs_l2.json")
boot = load(REV / "results_cohort_bootstrap.json")
stat = load(REV / "results_stat_significance.json")
follow = load(REV / "results_conclusions_followup.json")

checks = []


# ------------------------------------------------------------------ per-cell z statistics (needed by several checks)
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
per_cell = {}
for _dom in ["crcval", "nct9000", "pm7180"]:
    _d = np.load(CK / f"ci_preds_{_dom}.npz", allow_pickle=False)
    _y = _d["y"]
    _n = len(_y)
    for _a in MODELS:
        for _b in MODELS:
            if _a == _b:
                continue
            _sw = (_d[f"pred_{_a}"] != _d[f"pred_{_b}"]) & (_d[f"conf_{_b}"] > _d[f"conf_{_a}"])
            _m = int(_sw.sum())
            if _m < 20:
                continue
            _z = (_d[f"pred_{_b}"][_sw] == _y[_sw]).astype(np.int8) - (_d[f"pred_{_a}"][_sw] == _y[_sw]).astype(np.int8)
            per_cell[f"{_dom}|{_a}->{_b}"] = {"m": _m, "n": _n, "D": _m / _n, "p_plus": float((_z == 1).mean()), "p_minus": float((_z == -1).mean()), "var_z": float(_z.var())}



def add(cid, claim, verdict, evidence, note=""):
    checks.append({"id": cid, "claim": claim, "verdict": verdict, "evidence": evidence, "note": note})


def close(a, b, tol=5e-4):
    return abs(float(a) - float(b)) <= tol


# ------------------------------------------------------------------ Table 4
cells = zero["cells"]
TAUS = ["0", "0.01", "0.02", "0.05", "0.1"]
counts = {}
for t in TAUS:
    c = {"deploy": 0, "reject": 0, "audit": 0}
    for cell in cells:
        c[cell["action"][t]] += 1
    counts[t] = c
paper_counts = {"0": (13, 7, 16), "0.01": (12, 16, 8), "0.02": (12, 18, 6), "0.05": (11, 19, 6), "0.1": (4, 29, 3)}
got = {t: (counts[t]["deploy"], counts[t]["reject"], counts[t]["audit"]) for t in TAUS}
add("C01", "Table 4 counts 13/7/16, 12/16/8, 12/18/6, 11/19/6, 4/29/3", "PASS" if got == paper_counts else "FAIL", {"recomputed": got, "paper": paper_counts})

mean_delta = {t: round(float(np.mean([c["delta"] for c in cells if c["action"][t] == "deploy"])), 4) for t in TAUS}
paper_md = {"0": 0.0969, "0.01": 0.1046, "0.02": 0.1046, "0.05": 0.1097, "0.1": 0.1500}
add("C02", "Table 4 mean realised gain of deployed cells 0.0969/0.1046/0.1046/0.1097/0.1500", "PASS" if all(close(mean_delta[t], paper_md[t], 6e-4) for t in TAUS) else "FAIL", mean_delta)

dep = [got[t][0] for t in TAUS]
mds = [mean_delta[t] for t in TAUS]
add("C03", "Fewer cells deploy and the mean gain rises as tau rises", "PASS" if all(dep[i] >= dep[i + 1] for i in range(4)) and all(mds[i] <= mds[i + 1] for i in range(4)) else "FAIL", {"deploy": dep, "mean_delta": mds})

d02 = [c for c in cells if c["action"]["0.02"] == "deploy"]
pairs = sorted({f"{c['a']}->{c['b']}" for c in d02})
doms = sorted({c["domain"] for c in d02})
add("C04", "The 12 deployments at tau=0.02 are physics->ctranspath/phikon and resnet18->ctranspath/phikon in all three settings", "PASS" if len(d02) == 12 and pairs == ["physics->ctranspath", "physics->phikon", "resnet18->ctranspath", "resnet18->phikon"] and len(doms) == 3 else "FAIL", {"n": len(d02), "pairs": pairs, "domains": doms})

dom_counts = {}
for dom in ["crcval", "nct9000", "pm7180"]:
    sub = [c for c in cells if c["domain"] == dom]
    for t in ["0", "0.1"]:
        cc = {"deploy": 0, "reject": 0, "audit": 0}
        for c in sub:
            cc[c["action"][t]] += 1
        dom_counts[f"{dom}@{t}"] = cc
ok_dom = dom_counts["crcval@0"] == {"deploy": 5, "reject": 3, "audit": 4} and dom_counts["pm7180@0"] == {"deploy": 4, "reject": 2, "audit": 6} and dom_counts["crcval@0.1"]["deploy"] == 0 and dom_counts["pm7180@0.1"]["deploy"] == 2
add("C05", "Two renderings: tau=0 native 5/3/4 vs PathMNIST 4/2/6; tau=0.10 native 0 deploy vs PathMNIST 2", "PASS" if ok_dom else "FAIL", dom_counts)

rej = [c for c in cells if c["action"]["0"] == "reject"]
sharp_by = {(s["domain"], s["a"], s["b"]): s for s in sharp["cells"]}
hi_neg = sum(1 for c in rej if sharp_by[(c["domain"], c["a"], c["b"])]["sharp_hi"] < 0)
neg_delta = sum(1 for c in rej if c["delta"] < 0)
add("C06", "The 7 rejections at tau=0 have upper endpoint below zero and a realised loss", "PASS" if len(rej) == 7 and hi_neg == 7 and neg_delta == 7 else "FAIL", {"n": len(rej), "hi_below_0": hi_neg, "delta_below_0": neg_delta})

dep0 = [c for c in cells if c["action"]["0"] == "deploy"]
aud0 = [c for c in cells if c["action"]["0"] == "audit"]
share_dep = [c["qAB"] / c["qA"] for c in dep0]
share_aud = [c["qAB"] / c["qA"] for c in aud0]
add("C07", "The deployments are pairs where B is much better and the shared error mass is small", "PASS" if float(np.median(share_dep)) < float(np.median(share_aud)) and all(c["delta"] > 0 for c in dep0) else "QUALIFY", {"median_share_deploy": round(float(np.median(share_dep)), 4), "median_share_audit": round(float(np.median(share_aud)), 4), "all_delta_positive": bool(all(c["delta"] > 0 for c in dep0))})

# ------------------------------------------------------------------ CP ladder
rows = {r["k"]: r for r in ladder_cp["rows"] if r["rule"] == "cp95"}
cl = {int(k.split("=")[1]): v for k, v in ladder_cp["cell_level"].items()}
med_w = [cl[k]["median_of_cell_mean_widths"] for k in (25, 50, 100, 200)]
cov = [rows[k]["coverage"] for k in (25, 50, 100, 200)]
add("C08", "Table 3 L3 medians 0.022/0.014/0.00857/0.00571 and coverage 0.993/0.991/0.996/0.998", "PASS" if all(close(a, b, 6e-4) for a, b in zip(med_w, [0.022, 0.014, 0.00857, 0.00571])) and all(close(a, b, 6e-4) for a, b in zip(cov, [0.993, 0.991, 0.996, 0.998])) else "FAIL", {"median_of_cell_mean_widths": [round(float(x), 6) for x in med_w], "coverage": [round(float(x), 6) for x in cov]})
add("C09", "Clopper-Pearson never produces a point interval; zero-width share 0 at every budget", "PASS" if all(rows[k]["zero_width_share"] == 0 for k in (25, 50, 100, 200)) and all(cl[k]["n_cells_median_width_zero"] == 0 for k in (25, 50, 100, 200)) else "FAIL", {"zero_width_share": [rows[k]["zero_width_share"] for k in (25, 50, 100, 200)], "n_cells_median_zero": [cl[k]["n_cells_median_width_zero"] for k in (25, 50, 100, 200)]})
mw = [rows[k]["mean_width"] * 1000 for k in (25, 50, 100, 200)]
add("C10", "Mean width 28.8/19.3/13.1/9.4 (x1e-3), falling monotonically", "PASS" if [round(x, 1) for x in mw] == [28.8, 19.3, 13.1, 9.4] else "FAIL", {"mean_width_x1e3": [round(float(x), 2) for x in mw]})
pcc = {int(k.split("=")[1]): v for k, v in ladder_cp["per_cell_comparison"].items()}
n_l2 = [pcc[k]["n_realised_below_L2"] for k in (25, 50, 100, 200)]
n_l1 = [pcc[k]["n_realised_below_L1"] for k in (25, 50, 100, 200)]
add("C11", "Narrower than L2 in 7/10/20/24 of 29; narrower than L1 in 22/25/33/35 of 36", "PASS" if n_l2 == [7, 10, 20, 24] and n_l1 == [22, 25, 33, 35] and pcc[25]["n_cells_with_L2"] == 29 and pcc[25]["n_cells"] == 36 else "FAIL", {"below_L2": n_l2, "below_L1": n_l1, "den_L2": pcc[25]["n_cells_with_L2"], "den_L1": pcc[25]["n_cells"]})

nrm = {r["k"]: r for r in ladder_realized["rows"] if r["rule"] == "normal"}
pooled = [nrm[k]["coverage"] for k in (25, 50, 100, 200)]
posw = [nrm[k]["coverage_given_positive_width"] for k in (25, 50, 100, 200)]
zero95 = [nrm[k]["zero_width_share"] for k in (25, 50, 100, 200)]
add("C12", "The normal form covers 0.939/0.947/0.939/0.930 on the draws where it produces an interval, and 0.779/0.857/0.909/0.946 overall", "PASS" if [round(float(x), 3) for x in pooled] == [0.779, 0.857, 0.909, 0.946] and [round(float(x), 3) for x in posw] == [0.939, 0.947, 0.939, 0.93] else "FAIL", {"pooled_coverage": [round(float(x), 4) for x in pooled], "coverage_given_positive_width": [round(float(x), 4) for x in posw], "zero_width_share": [round(float(x), 4) for x in zero95]})

# ------------------------------------------------------------------ stress (CP)
grid = {(g["k"], g["tau_mode"]): g for g in stress_cp["grid"]}
aud = [grid[(k, "abs002")]["audit_rate"] for k in (25, 50, 100, 200)]
add("C13", "Audit rate at tau=0.02 falls 0.113/0.078/0.045/0.025", "PASS" if [round(x, 3) for x in aud] == [0.113, 0.078, 0.045, 0.025] else "FAIL", {"audit_rate_t002": [round(float(x), 4) for x in aud]})
fd = [grid[(k, "abs002")]["false_deploy_rate"] for k in (25, 50, 100, 200)]
add("C14", "False certification 0.000069 at 25 labels and 0.000000 at larger budgets", "PASS" if [round(x, 6) for x in fd] == [0.000069, 0.0, 0.0, 0.0] else "FAIL", {"false_deploy_t002": fd})
aud0 = [grid[(k, "abs0")]["audit_rate"] for k in (25, 50, 100, 200)]
add("C15", "tau=0 audit rate 0.180 at 25, falling to 0.139/0.134/0.131", "PASS" if [round(x, 3) for x in aud0] == [0.180, 0.139, 0.134, 0.131] else "FAIL", {"audit_rate_t0": [round(float(x), 4) for x in aud0]})
fd0 = grid[(25, "abs0")]["false_deploy_rate"]
fd005 = grid[(25, "abs005")]["false_deploy_rate"]
add("C16", "Higher threshold makes a false deploy slightly more likely (0.000069 at tau=0 vs 0.000208 at tau=0.05)", "PASS" if fd005 > fd0 else "FAIL", {"fd_tau0_25": fd0, "fd_tau005_25": fd005})
fr = [grid[(k, "abs0")]["false_reject_rate"] for k in (25, 50, 100, 200)]
add("C17", "False-reject rate 0.000694 at 50 labels (tau=0)", "PASS" if close(fr[1], 0.000694, 1e-6) else "FAIL", {"false_reject_t0": fr})

# ------------------------------------------------------------------ selection
sel = {(r["k"], r["arm"]): r for r in sel_cp["rows"] if r["arm"] != "selection_diagnostics"}
prereg = [sel[(25, "preregistered")]["coverage"], sel[(100, "preregistered")]["coverage"]]
same = [sel[(25, "same_labels")]["coverage"], sel[(100, "same_labels")]["coverage"]]
split = [sel[(25, "split_labels")]["coverage"], sel[(100, "split_labels")]["coverage"]]
active = [sel[(25, "active")]["coverage"], sel[(100, "active")]["coverage"]]
ok_a = [round(x, 3) for x in prereg] == [0.996, 0.995] and round(same[0], 3) == 0.999 and round(split[0], 3) == 0.988 and round(active[0], 3) == 1.0 and all(0.995 <= round(x, 3) <= 0.998 for x in [prereg[1], same[1], split[1]])
add("C18", "Panel A: four arms 0.996/0.999/0.988/1.000 at 25; 0.995 to 0.998 at 100", "PASS" if ok_a else "FAIL", {"preregistered": [round(x, 4) for x in prereg], "same_labels": [round(x, 4) for x in same], "split_labels": [round(x, 4) for x in split], "active": [round(x, 4) for x in active]})
cost = {a: [sel[(25, a)]["labels_per_decision"], sel[(100, a)]["labels_per_decision"]] for a in ["preregistered", "same_labels", "split_labels"]}
add("C19", "Panel A label cost 25.0 / 275.0 / 300.0 at 25 labels (1053.7 / 1153.7 at 100)", "PASS" if cost["preregistered"][0] == 25.0 and cost["same_labels"][0] == 275.0 and cost["split_labels"][0] == 300.0 and close(cost["same_labels"][1], 1053.7, 0.05) and close(cost["split_labels"][1], 1153.7, 0.05) else "FAIL", {k: [round(x, 2) for x in v] for k, v in cost.items()})
pre = sel_cp["preregistered_pair"]
best = sel_cp["true_best_pair"]
add("C20", "Pre-registered pair is physics->phikon in all three settings, has the largest lower endpoint, and is also the largest realised gain", "PASS" if all(pre[d]["pair"] == "physics->phikon" for d in pre) and all(pre[d]["pair"] == best[d]["pair"] for d in pre) else "FAIL", {"preregistered": {d: pre[d]["pair"] for d in pre}, "true_best": {d: best[d]["pair"] for d in best}})
diag = {r["k"]: r for r in sel_cp["rows"] if r["arm"] == "selection_diagnostics"}
tops = [diag[k]["frac_picked_truly_best"] for k in (25, 50, 100)]
bias = [diag[k]["mean_est_minus_delta"] for k in (25, 50, 100)]
add("C21", "Selected pair is truly best in 93.7%/97.7%/99.4%; bias 0.000923/0.000202/0.000254", "PASS" if [round(x, 3) for x in tops] == [0.937, 0.977, 0.994] and [round(x, 6) for x in bias] == [0.000923, 0.000202, 0.000254] else "FAIL", {"frac_truly_best": [round(x, 4) for x in tops], "mean_bias": [round(x, 7) for x in bias]})

nb = panel_b["numbers"]
arms = {"uniform": ["uniform_cov_25", "uniform_cov_100"], "stratified": ["stratified_cov_25", "stratified_cov_100"], "two_phase": ["two_phase_cov_25", "two_phase_cov_100"], "top_gap": ["top_gap_cov_25", "top_gap_cov_100"]}
paper_b = {"uniform": [0.756, 0.900], "stratified": [0.762, 0.903], "two_phase": [0.630, 0.808], "top_gap": [0.273, 0.303]}
gotb = {a: [float(nb[k]) for k in keys] for a, keys in arms.items()}
add("C22", "Panel B: 0.756/0.900, 0.762/0.903, 0.630/0.808, 0.273/0.303", "PASS" if all(close(gotb[a][0], paper_b[a][0], 6e-4) and close(gotb[a][1], paper_b[a][1], 6e-4) for a in arms) else "FAIL", gotb)
diffs = [round(gotb["stratified"][0] - gotb["uniform"][0], 4), round(gotb["stratified"][1] - gotb["uniform"][1], 4)]
mdd = stat["Q3_selection"]["min_detectable_difference_95"]
add("C23", "Stratified allocation is statistically indistinguishable from random sampling: 0.006 and 0.003, inside the 0.025 minimum detectable difference", "PASS" if max(abs(d) for d in diffs) < mdd and [round(abs(d), 3) for d in diffs] == [0.006, 0.003] else "FAIL", {"differences": diffs, "min_detectable_difference": mdd})
add("C24", "Largest-gap arm: the realized gain falls outside the interval in about three quarters of draws", "PASS" if [round(1 - x, 3) for x in gotb["top_gap"]] == [0.727, 0.697] else "FAIL", {"coverage": gotb["top_gap"], "outside": [round(1 - x, 3) for x in gotb["top_gap"]]})
add("C25", "Under the discrete-aware rule the largest-gap arm covers 1.000 in panel A", "PASS" if round(active[0], 3) == 1.0 and round(active[1], 3) == 1.0 else "FAIL", {"active_coverage": [round(x, 4) for x in active]})

# ------------------------------------------------------------------ case-study medians
s = sharp["summary"]
pairs_med = {"median_D": (s["median_D"], 0.0468), "median_qA": (s["median_qA"], 0.0445), "median_qB": (s["median_qB"], 0.0445), "median_qAB": (s["median_qAB"], 0.0094), "median_A_only": (s["median_A_only"], 0.0269), "median_width_sharp": (s["median_width_sharp"], 0.0187), "min_width": (s["min_width_sharp"], 0.0039), "max_width": (s["max_width_sharp"], 0.173)}
add("C26", "6.2 medians D 0.0468, qA=qB 0.0445, qAB 0.0094, exclusive 0.0269, width 0.0187 (min 0.0039, max 0.173)", "PASS" if all(close(a, b, 6e-4) for a, b in pairs_med.values()) else "FAIL", {k: round(float(v[0]), 6) for k, v in pairs_med.items()})
ls = ladder["summary"]
add("C27", "Median qAB/qA 0.455, max 0.808, min 0.019", "PASS" if close(ls["median_shared_share"], 0.455, 6e-4) and close(ls["max_shared_share"], 0.808, 6e-4) and close(ls["min_shared_share"], 0.019, 6e-4) else "FAIL", {"median": ls["median_shared_share"], "max": ls["max_shared_share"], "min": ls["min_shared_share"]})
add("C28", "L2 feasible in 29 cells, refuted in 7", "PASS" if ls["n_L2_feasible"] == 29 and ls["n_L2_refuted"] == 7 else "FAIL", {"feasible": ls["n_L2_feasible"], "refuted": ls["n_L2_refuted"]})


byw = sorted([c for c in sharp["cells"] if f"{c['domain']}|{c['a']}->{c['b']}" in per_cell], key=lambda c: c["width_sharp"])


def desc(c):
    v = per_cell[f"{c['domain']}|{c['a']}->{c['b']}"]
    return {"cell": f"{c['domain']} {c['a']}->{c['b']}", "width": round(c["width_sharp"], 5), "m": v["m"], "D": round(c["D"], 4), "qA_minus_qB": round(c["qA"] - c["qB"], 4), "p_plus": round(v["p_plus"], 3), "p_minus": round(v["p_minus"], 3)}


narrow3 = [desc(c) for c in byw[:3]]
wide3 = [desc(c) for c in byw[-3:]]
ok_nw = all(w["m"] >= 500 and w["p_minus"] > 0 for w in wide3) and all(n["m"] <= 60 or (abs(n["qA_minus_qB"]) >= 0.05 and min(n["p_plus"], n["p_minus"]) < 0.1) for n in narrow3)
add("C29", "Widest intervals come from large switch sets where the two models exchange errors in both directions; the narrowest come from small switch sets or a strong asymmetry that drives one repair mass near zero", "PASS" if ok_nw else "FAIL", {"narrowest": narrow3, "widest": wide3})

# ------------------------------------------------------------------ sensitivity
summ = sens["summary"]
raw, pct, dis = summ["raw"], summ["percentile"], summ["disagree"]
got_s = {"raw0": [raw["tau0"][k] for k in ("deploy", "reject", "audit")], "pct0": [pct["tau0"][k] for k in ("deploy", "reject", "audit")], "dis0": [dis["tau0"][k] for k in ("deploy", "reject", "audit")], "raw002": [raw["tau0.02"][k] for k in ("deploy", "reject", "audit")], "pct002": [pct["tau0.02"][k] for k in ("deploy", "reject", "audit")], "dis002": [dis["tau0.02"][k] for k in ("deploy", "reject", "audit")]}
add("C30", "Table 7 action counts raw 13/7/16 and 12/18/6; percentile 12/12/12 and 12/18/6; disagreement 17/17/2 and 14/21/1", "PASS" if got_s["raw0"] == [13, 7, 16] and got_s["pct0"] == [12, 12, 12] and got_s["dis0"] == [17, 17, 2] and got_s["raw002"] == [12, 18, 6] and got_s["pct002"] == [12, 18, 6] and got_s["dis002"] == [14, 21, 1] else "FAIL", got_s)
ad = sens["action_differences"]
t7 = load(REV / "results_table7.json")["comparisons"]


def per_tau(name, tau):
    node = t7[name]["per_tau"]
    for key in (tau, tau.replace("0.", "0.0"), tau.replace("tau0.02", "tau002")):
        if key in node:
            return node[key]["n_changed"]
    raise KeyError((name, list(node)))


n_pct0, n_pct2 = per_tau("raw_vs_percentile", "tau0"), per_tau("raw_vs_percentile", "tau0.02")
n_dis0, n_dis2 = per_tau("raw_vs_disagree", "tau0"), per_tau("raw_vs_disagree", "tau0.02")
add("C31", "6 of 36 actions differ under percentile at tau=0 and 0 at tau=0.02; disagreement changes 14 and 5", "PASS" if (n_pct0, n_pct2, n_dis0, n_dis2) == (6, 0, 14, 5) else "FAIL", {"percentile": [n_pct0, n_pct2], "disagree": [n_dis0, n_dis2], "pooled_in_json": ad})

# ------------------------------------------------------------------ bootstrap
agg0 = boot["aggregate"]["0.0"]
agg2 = boot["aggregate"]["0.02"]
add("C32", "Case-level redraw: expected flips 0.878 at tau=0 and 0.001 at tau=0.02; 6 cells within 3 SE and 2 within 1 SE", "PASS" if close(agg0["expected_case_level_flips"], 0.878, 6e-4) and close(agg2["expected_case_level_flips"], 0.001, 6e-4) and agg0["cells_with_margin_under_3_se"] == 6 and agg0["cells_with_margin_under_1_se"] == 2 else "FAIL", {"t0": agg0, "t002": agg2})
frag = []
for c in boot["cells"]:
    for t in ("0.0", "0.02"):
        d = c["decisions"][t]
        if d["margin_over_se"] < 1.0:
            frag.append({"cell": f"{c['domain']} {c['a']}->{c['b']}", "tau": t, "m": c["m"], "point": d["point"], "margin": round(d["margin"], 6), "margin_over_se": round(d["margin_over_se"], 3), "flip": d["case_flip_rate"], "lo": round(c["point"]["lo"], 6), "hi": round(c["point"]["hi"], 6)})
add("C33", "The two fragile cells have m=35, lower endpoint 0.000139 (flip 0.445) and upper endpoint 0.000557 (flip 0.305); at tau=0.02 neither is fragile", "PASS" if len(frag) == 2 and all(f["m"] == 35 for f in frag) and {round(f["margin"], 6) for f in frag} == {0.000139, 0.000557} and {round(f["flip"], 3) for f in frag} == {0.445, 0.305} else "FAIL", frag)
add("C34", "The counts are stable to about one decision", "PASS" if 0 < agg0["expected_case_level_flips"] <= 1.0 else "FAIL", {"expected_flips_tau0": agg0["expected_case_level_flips"], "n_cells": 36})

# ------------------------------------------------------------------ information floor
rows_f = []
var_max = max(v["var_z"] for v in per_cell.values())
n_gt_quarter = sum(1 for v in per_cell.values() if v["var_z"] > 0.25)
rows_f = []
for c in ladder["cells"]:
    if not c.get("L2_feasible"):
        continue
    v = per_cell.get(f"{c['domain']}|{c['a']}->{c['b']}")
    if v is None or c["w_L2"] <= 0:
        continue
    ratio = (c["D"] / c["w_L2"]) ** 2
    rows_f.append({"cell": f"{c['domain']}|{c['a']}->{c['b']}", "var_z": v["var_z"], "floor_quarter": 4 * Z95 ** 2 * 0.25 * ratio, "floor_measured": 4 * Z95 ** 2 * v["var_z"] * ratio, "floor_universal": 4 * Z95 ** 2 * 1.0 * ratio})
med = {k: round(float(np.median([r[k] for r in rows_f])), 3) for k in ("floor_quarter", "floor_measured", "floor_universal")}
fl = follow["floor"]
pr = follow["printed"]
add("C35", "Information floor: bound named with sigma_z; median 39.0 labels with each cell's own variance, above 25 in 19, 50 in 10, 100 in 2; distribution-free version 157.7; CP reaches the structural width at 50, 1.28x the floor", "PASS" if abs(med["floor_measured"] - 39.0) < 0.05 and fl["counts_above_measured"] == {"25": 19, "50": 10, "100": 2} and abs(fl["median_floor_uniform_variance"] - 157.7) < 0.05 and abs(fl["price_ratio"] - 1.284) < 0.001 and pr["price_ratio"] == "1.28" else "FAIL", {"median_floor_measured_var": med["floor_measured"], "counts_above_measured": fl["counts_above_measured"], "floor_uniform_variance": fl["median_floor_uniform_variance"], "price_ratio": fl["price_ratio"], "median_var_z": fl["median_var_z"], "max_var_z": fl["max_var_z"], "n_cells": len(per_cell)})
ratios = {k: float(l3l2["numbers"][f"ratio_{k}"]) for k in (25, 50, 100, 200)}
add("C36", "Median L3/L2 width ratio 1.51x at 25, 0.96 at 50, 0.59 at 100, 0.39 at 200; 50 labels beat the structural bound", "PASS" if [round(ratios[k], 2) for k in (25, 50, 100, 200)] == [1.51, 0.96, 0.59, 0.39] and ratios[50] < 1 and floorj["cp_first_budget_at_or_below_median_w_L2"] == 50 else "FAIL", {"ratios": {k: round(v, 4) for k, v in ratios.items()}, "first_below_l2": floorj["cp_first_budget_at_or_below_median_w_L2"]})
de = {int(k): stat["Q1_coverage"][k]["design_effect"] for k in ("25", "50", "100", "200")}
add("C37", "Design effect 2.451 at 50 labels and 3.039 at 100 labels", "PASS" if close(de[50], 2.451, 6e-4) and close(de[100], 3.039, 6e-4) else "FAIL", de)
add("C38", "Coverage numbers have wide uncertainty; the paper reports the pattern, not a precise estimate", "PASS" if mdd > 0.02 else "QUALIFY", {"min_detectable_difference": mdd, "design_effect_used": stat["Q3_selection"]["design_effect_used"]})

# ------------------------------------------------------------------ abstract / scope statements
audit_cells = counts["0"]["audit"]
decided = counts["0"]["deploy"] + counts["0"]["reject"]
add("C39", "Abstract: 'the identification step uses no new labels, and labels are spent only on the cells sent to audit'", "PASS" if audit_cells == 16 and decided == 20 else "FAIL", {"zero_label_decisions": decided, "cells_sent_to_audit": audit_cells})

counts_v = {"PASS": 0, "FAIL": 0, "QUALIFY": 0}
for c in checks:
    counts_v[c["verdict"]] += 1
out = {"n_checks": len(checks), "counts": counts_v, "checks": checks, "floor_detail": rows_f}
path = REV / "results_conclusions_vs_data.json"
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps({"n_checks": len(checks), "counts": counts_v}, ensure_ascii=False))
for c in checks:
    if c["verdict"] != "PASS":
        print(f"[{c['verdict']}] {c['id']}: {c['claim']}")
        if c["note"]:
            print("      ", c["note"])
print("floor median:", med)
print("cells:", len(per_cell), "max var", round(max(v["var_z"] for v in per_cell.values()), 4), "cells var>0.25:", sum(1 for v in per_cell.values() if v["var_z"] > 0.25))
print("written", path)
