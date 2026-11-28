"""Pair-level selection under a certification-first rule, with an honest label budget.

Section 5.4 of the paper describes an experiment in which the best model pair is chosen
on a batch of labels and then certified.  The implementation in `selection_safe.py` does
not do that: it loops over fixed pairs and varies only *where* inside one switch set the
labels are spent.  This script runs the experiment that the text describes.

Design (per domain, per draw, per per-pair budget k):
  stage 1  draw k labels from each pair's switch set; build the interval and the point
           estimate est_j for every pair j (cost: sum_j k labels).
  same     pick argmax_j est_j and certify that pair on the same labels (winner's curse).
  split    pick argmax_j est_j on stage-1 labels, certify on a fresh independent sample
           from the same switch set (cost: sum_j k + k).
  prereg   pick the pair by the validation table alone (largest sharp lower endpoint,
           no audit labels), then spend k labels on that pair.  This is the
           "select with what you already have" arm.
  active   same pre-registered pair, but the k labels go to the k largest gaps and are
           averaged with the uniform-sampling formula (outcome-dependent selection).

Reported: coverage of the selected pair's realised gain, median interval width, the
selection bias est_j* - delta_j*, how often the truly best pair is picked, and the
expected number of labels per decision.

Output: revision/results_selection_pair.json
"""
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = r"C:\Users\16948\Documents\医学教育"
CK = os.path.join(ROOT, "histotutor", "checkpoints")
OUT = os.path.join(ROOT, "audit_before_fusion_20261126", "revision",
                   "results_selection_pair_99.json")

DOMAINS = ["crcval", "nct9000", "pm7180"]
MODELS = ["physics", "resnet18", "ctranspath", "phikon"]
K_GRID = [25, 50, 100]
DRAWS = 400
SEED = 20261028
MIN_M = 40
Z95 = 2.5758  # pre-registered 99% nominal level (same stream as the 95% run)


def domain_cells(dom):
    """All ordered model pairs of one domain with at least MIN_M switched cases."""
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
            aa, bb = qA - qAB, qB - qAB
            lo = -min(D, bb) + max(0.0, D - qB)
            out.append({"domain": dom, "a": a, "b": b, "n": n, "m": m, "z": z,
                        "gap_order": np.argsort(-gap), "D": D,
                        "delta": D * float(z.mean()), "sharp_lo": lo})
    return out


def interval(z_samp, D, m, kk, complement=None):
    """Plain SRS interval for Delta = D * mean_C(z), sample sd + finite-population correction."""
    mu = float(z_samp.mean())
    sd = float(z_samp.std(ddof=1)) if len(z_samp) > 1 else 0.0
    h = Z95 * sd / np.sqrt(len(z_samp)) * np.sqrt(max(0.0, 1.0 - len(z_samp) / float(m if complement is None else m)))
    return D * mu, D * (mu - h), D * (mu + h)


def main():
    rng = np.random.default_rng(SEED)
    dom_cells = {d: domain_cells(d) for d in DOMAINS}

    # pre-registered pair: largest sharp lower endpoint from the validation table
    prereg = {}
    for d, cs in dom_cells.items():
        j = int(np.argmax([c["sharp_lo"] for c in cs]))
        best = int(np.argmax([c["delta"] for c in cs]))
        prereg[d] = cs[j]
        print("%s: pre-registered %s->%s (delta=%.4f, rank of delta=%d of %d)" % (
            d, cs[j]["a"], cs[j]["b"], cs[j]["delta"],
            int((np.array([c["delta"] for c in cs]) > cs[j]["delta"]).sum()) + 1, len(cs)),
            flush=True)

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
                    est, lo, hi = interval(c["z"][smp], c["D"], c["m"], kk)
                    stage1.append({"c": c, "smp": smp, "est": est, "lo": lo, "hi": hi, "kk": kk})
                n_pairs = len(cs)
                cost_same = sum(s["kk"] for s in stage1)

                # --- same labels: winner's curse ---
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
                sel_count[(c["domain"], c["a"], c["b"])] = sel_count.get(
                    (c["domain"], c["a"], c["b"]), 0) + 1

                # --- split labels: fresh independent sample for certification ---
                avail = np.setdiff1d(np.arange(c["m"]), s["smp"])
                kk2 = min(k, len(avail))
                smp2 = rng.choice(avail, size=kk2, replace=False)
                est2, lo2, hi2 = interval(c["z"][smp2], c["D"], c["m"], kk2)
                stat["split_labels"]["tot"] += 1
                stat["split_labels"]["hit"] += int(lo2 <= c["delta"] <= hi2)
                stat["split_labels"]["w"].append(hi2 - lo2)
                stat["split_labels"]["labels"] += cost_same + kk2

                # --- pre-registered pair, uniform labels ---
                cp = prereg[d]
                kkp = min(k, cp["m"])
                smpp = rng.choice(cp["m"], size=kkp, replace=False)
                estp, lop, hip = interval(cp["z"][smpp], cp["D"], cp["m"], kkp)
                stat["preregistered"]["tot"] += 1
                stat["preregistered"]["hit"] += int(lop <= cp["delta"] <= hip)
                stat["preregistered"]["w"].append(hip - lop)
                stat["preregistered"]["labels"] += kkp

                # --- pre-registered pair, outcome-selected labels (top gaps) ---
                smpa = cp["gap_order"][:kkp]
                esta, loa, hia = interval(cp["z"][smpa], cp["D"], cp["m"], kkp)
                stat["active"]["tot"] += 1
                stat["active"]["hit"] += int(loa <= cp["delta"] <= hia)
                stat["active"]["w"].append(hia - loa)
                stat["active"]["labels"] += kkp

        for a in arms:
            st = stat[a]
            rows.append({
                "k": k, "arm": a,
                "coverage": st["hit"] / float(st["tot"]),
                "n_eval": st["tot"],
                "median_width": float(np.median(st["w"])),
                "mean_width": float(np.mean(st["w"])),
                "labels_per_decision": st["labels"] / float(st["tot"]),
            })
        rows.append({"k": k, "arm": "selection_diagnostics",
                     "mean_est_minus_delta": float(np.mean(bias)),
                     "frac_picked_truly_best": top_ok / float(sum(
                         s["tot"] for s in stat.values()) / len(arms)),
                     "n_draws": stat["same_labels"]["tot"],
                     "distinct_pairs_picked": len(sel_count)})

    out = {"config": {"draws": DRAWS, "seed": SEED, "k_grid": K_GRID, "min_m": MIN_M,
                      "domains": DOMAINS},
           "n_pairs_per_domain": {d: len(v) for d, v in dom_cells.items()},
           "preregistered_pair": {d: {"pair": "%s->%s" % (c["a"], c["b"]),
                                      "delta": c["delta"], "sharp_lo": c["sharp_lo"]}
                                  for d, c in prereg.items()},
           "true_best_pair": {d: {"pair": "%s->%s" % (cs[int(np.argmax([x["delta"] for x in cs]))]["a"],
                                                      cs[int(np.argmax([x["delta"] for x in cs]))]["b"]),
                                  "delta": float(max(x["delta"] for x in cs))}
                              for d, cs in dom_cells.items()},
           "rows": rows}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for r in rows:
        if r["arm"] == "selection_diagnostics":
            print("k=%3d diagnostics bias=%+.5f top_ok=%.3f" % (
                r["k"], r["mean_est_minus_delta"], r["frac_picked_truly_best"]))
        else:
            print("k=%3d %-14s cov=%.4f width=%.5f labels/decision=%.1f" % (
                r["k"], r["arm"], r["coverage"], r["median_width"], r["labels_per_decision"]))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
