"""Panel A of Section 5.4, run with the discrete-aware rule.

Same design as `selection_pair_99.py` (which used the 99% Wald rule): per domain, per
draw, per per-pair budget k,

  stage 1  draw k labels from each pair's change set; build the interval and the point
           estimate est_j for every pair j (cost: sum_j k labels).
  same     pick argmax_j est_j, certify on the same labels (winner's curse).
  split    pick argmax_j est_j on stage-1 labels, certify on a fresh sample.
  prereg   pick the pair from the validation table alone, then spend k labels on it.
  active   same pair, but the k labels go to the k largest gaps.

The only change from the 99% run is the interval: a two-sided Clopper-Pearson
(Bonferroni) interval on the two indicator arms of z in {-1,0,+1}, at 95% nominal.

Output: revision/results_selection_pair_cp.json
"""
import json
import os
import sys

import numpy as np
from scipy.special import betaincinv

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = r"C:\Users\16948\Documents\医学教育"
CK = os.path.join(ROOT, "histotutor", "checkpoints")
OUT = os.path.join(ROOT, "audit_before_fusion_20261126", "revision",
                   "results_selection_pair_cp_v2.json")

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
K_GRID = [25, 50, 100]
DRAWS = 400
SEED = 20261028
MIN_M = 40
ALPHA = 0.05
A4 = ALPHA / 4.0   # four tails (two arms x two endpoints): two-sided level 1 - alpha


def cp_lo(a, k, alpha):
    if a <= 0:
        return 0.0
    return float(betaincinv(a, k - a + 1, alpha))


def cp_hi(a, k, alpha):
    if a >= k:
        return 1.0
    return float(betaincinv(a + 1, k - a, 1.0 - alpha))


def domain_cells(dom):
    with np.load(os.path.join(CK, "ci_preds_%s.npz" % dom), allow_pickle=True) as f:
        y = np.asarray(f["y"], dtype=np.int64).ravel()
        pred = {m: np.asarray(f["pred_%s" % m], dtype=np.int64).ravel() for m in MODELS}
        conf = {m: np.asarray(f["conf_%s" % m], dtype=np.float64).ravel() for m in MODELS}
    n = len(y)
    out = []
    for a in MODELS:
        for b in MODELS:
            if a == b:
                continue
            ca = pred[a] == y
            cb = pred[b] == y
            sw = (pred[a] != pred[b]) & (conf[b] > conf[a])
            m = int(sw.sum())
            if m < MIN_M:
                continue
            z = (cb.astype(np.int8) - ca.astype(np.int8))[sw].astype(np.int64)
            gap = np.abs(conf[b] - conf[a])[sw]
            D = m / float(n)
            qA = float((~ca).mean())
            qB = float((~cb).mean())
            qAB = float(((~ca) & (~cb)).mean())
            bb = qB - qAB
            lo = -min(D, bb) + max(0.0, D - qB)
            out.append({"domain": dom, "a": a, "b": b, "n": n, "m": m, "z": z,
                        "gap_order": np.argsort(-gap), "D": D,
                        "delta": D * float(z.mean()), "sharp_lo": lo})
    return out


def interval(z_samp, D, m=None):
    """Clopper-Pearson interval for Delta = D * mean(z) on the drawn sample.

    When the draw is the whole change set the population mean is known, so the
    certificate is the exact point; otherwise four tails at alpha/4.
    """
    k = len(z_samp)
    ap = int((z_samp == 1).sum())
    am = int((z_samp == -1).sum())
    est = float(z_samp.mean())
    if m is not None and k >= m:
        return D * est, D * est, D * est
    lo = cp_lo(ap, k, A4) - cp_hi(am, k, A4)
    hi = cp_hi(ap, k, A4) - cp_lo(am, k, A4)
    return D * est, D * lo, D * hi


def main():
    rng = np.random.default_rng(SEED)
    dom_cells = {d: domain_cells(d) for d in DOMAINS}

    prereg = {}
    for d, cs in dom_cells.items():
        j = int(np.argmax([c["sharp_lo"] for c in cs]))
        prereg[d] = cs[j]
        best = int(np.argmax([c["delta"] for c in cs]))
        print("%s: pre-registered %s->%s (delta=%.4f) ; true best %s->%s (delta=%.4f)" % (
            d, cs[j]["a"], cs[j]["b"], cs[j]["delta"],
            cs[best]["a"], cs[best]["b"], cs[best]["delta"]), flush=True)

    arms = ["same_labels", "split_labels", "preregistered", "active"]
    rows = []
    for k in K_GRID:
        stat = {a: {"hit": 0, "tot": 0, "w": [], "labels": 0} for a in arms}
        bias, top_ok, sel_count = [], 0, {}
        for d, cs in dom_cells.items():
            for _ in range(DRAWS):
                stage1 = []
                for c in cs:
                    kk = min(k, c["m"])
                    smp = rng.choice(c["m"], size=kk, replace=False)
                    est, lo, hi = interval(c["z"][smp], c["D"], c["m"])
                    stage1.append({"c": c, "smp": smp, "est": est, "lo": lo, "hi": hi,
                                   "kk": kk})
                n_pairs = len(cs)
                cost_same = sum(s["kk"] for s in stage1)

                j = max(range(n_pairs), key=lambda i: stage1[i]["est"])
                s = stage1[j]
                c = s["c"]
                stat["same_labels"]["tot"] += 1
                stat["same_labels"]["hit"] += int(s["lo"] <= c["delta"] <= s["hi"])
                stat["same_labels"]["w"].append(s["hi"] - s["lo"])
                stat["same_labels"]["labels"] += cost_same
                bias.append(s["est"] - c["delta"])
                best_j = int(np.argmax([x["c"]["delta"] for x in stage1]))
                top_ok += int(j == best_j)
                key = (c["domain"], c["a"], c["b"])
                sel_count[key] = sel_count.get(key, 0) + 1

                avail = np.setdiff1d(np.arange(c["m"]), s["smp"])
                kk2 = min(k, len(avail))
                smp2 = rng.choice(avail, size=kk2, replace=False)
                est2, lo2, hi2 = interval(c["z"][smp2], c["D"], c["m"])
                stat["split_labels"]["tot"] += 1
                stat["split_labels"]["hit"] += int(lo2 <= c["delta"] <= hi2)
                stat["split_labels"]["w"].append(hi2 - lo2)
                stat["split_labels"]["labels"] += cost_same + kk2

                cp = prereg[d]
                kkp = min(k, cp["m"])
                smpp = rng.choice(cp["m"], size=kkp, replace=False)
                estp, lop, hip = interval(cp["z"][smpp], cp["D"], cp["m"])
                stat["preregistered"]["tot"] += 1
                stat["preregistered"]["hit"] += int(lop <= cp["delta"] <= hip)
                stat["preregistered"]["w"].append(hip - lop)
                stat["preregistered"]["labels"] += kkp

                smpa = cp["gap_order"][:kkp]
                est_a, lo_a, hi_a = interval(cp["z"][smpa], cp["D"], cp["m"])
                stat["active"]["tot"] += 1
                stat["active"]["hit"] += int(lo_a <= cp["delta"] <= hi_a)
                stat["active"]["w"].append(hi_a - lo_a)
                stat["active"]["labels"] += kkp

        for a in arms:
            st = stat[a]
            rows.append({
                "k": k, "arm": a, "rule": "cp4",
                "coverage": st["hit"] / float(st["tot"]),
                "n_eval": st["tot"],
                "median_width": float(np.median(st["w"])),
                "mean_width": float(np.mean(st["w"])),
                "labels_per_decision": st["labels"] / float(st["tot"]),
            })
        rows.append({"k": k, "arm": "selection_diagnostics",
                     "mean_est_minus_delta": float(np.mean(bias)),
                     "frac_picked_truly_best": top_ok / float(stat["same_labels"]["tot"]),
                     "n_draws": stat["same_labels"]["tot"],
                     "distinct_pairs_picked": len(sel_count)})

    out = {"config": {"draws": DRAWS, "seed": SEED, "k_grid": K_GRID, "min_m": MIN_M,
                      "domains": DOMAINS, "alpha": ALPHA, "tail_budget": A4, "rule": "cp4"},
           "n_pairs_per_domain": {d: len(v) for d, v in dom_cells.items()},
           "preregistered_pair": {d: {"pair": "%s->%s" % (c["a"], c["b"]),
                                      "delta": c["delta"], "sharp_lo": c["sharp_lo"]}
                                  for d, c in prereg.items()},
           "true_best_pair": {d: {"pair": "%s->%s" % (
               cs[int(np.argmax([x["delta"] for x in cs]))]["a"],
               cs[int(np.argmax([x["delta"] for x in cs]))]["b"]),
               "delta": float(max(x["delta"] for x in cs))}
               for d, cs in dom_cells.items()},
           "rows": rows}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for r in rows:
        if r["arm"] == "selection_diagnostics":
            print("k=%3d diagnostics bias=%+.6f top_ok=%.4f distinct=%d" % (
                r["k"], r["mean_est_minus_delta"], r["frac_picked_truly_best"],
                r["distinct_pairs_picked"]))
        else:
            print("k=%3d %-14s cov=%.4f medw=%.6f meanw=%.6f labels=%.1f" % (
                r["k"], r["arm"], r["coverage"], r["median_width"],
                r["mean_width"], r["labels_per_decision"]))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
