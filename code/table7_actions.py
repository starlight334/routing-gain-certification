"""Recompute the confidence-definition action differences reported as "6 of 72" and
"19 of 72" in Section 6.5, directly from the per-cell action strings.

Counts are reported per threshold and pooled, so the paper can state the numerator
and the denominator explicitly instead of mixing a single-threshold count with a
pooled denominator.
"""
import json
import os
import sys
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = r"C:\Users\16948\Documents\医学教育"
SRC = os.path.join(ROOT, "audit_before_fusion_20261126", "inputs", "实验数据",
                   "置信度定义敏感性实验.json")
OUT = os.path.join(ROOT, "audit_before_fusion_20261126", "revision", "results_table7.json")

PAIRS = [("raw", "percentile"), ("raw", "disagree")]
TAUS = [("tau0", "action_tau0"), ("tau002", "action_tau002")]


def main():
    with open(SRC, encoding="utf-8") as fh:
        d = json.load(fh)
    cells = d["cells"]
    out = {"n_cells": len(cells), "n_cell_threshold_decisions": len(cells) * len(TAUS),
           "reported_in_json": d.get("action_differences"), "comparisons": {}}
    for a, b in PAIRS:
        rec = {"per_tau": {}, "total_changed": 0, "transitions": Counter()}
        for tau_name, key in TAUS:
            changed = []
            for c in cells:
                aa, bb = c[a][key], c[b][key]
                if aa != bb:
                    changed.append({"domain": c["domain"], "pair": c["pair"],
                                    "from": bb, "to": aa})
                    rec["transitions"]["%s->%s" % (bb, aa)] += 1
            rec["per_tau"][tau_name] = {
                "n_changed": len(changed),
                "share_of_cells": len(changed) / float(len(cells)),
                "cells": changed,
            }
            rec["total_changed"] += len(changed)
        rec["share_of_pooled_decisions"] = rec["total_changed"] / float(len(cells) * len(TAUS))
        rec["transitions"] = dict(rec["transitions"])
        out["comparisons"]["%s_vs_%s" % (a, b)] = rec
        print("%s vs %s: tau0=%d tau002=%d total=%d of %d" % (
            a, b, rec["per_tau"]["tau0"]["n_changed"], rec["per_tau"]["tau002"]["n_changed"],
            rec["total_changed"], len(cells) * len(TAUS)), flush=True)
        print("   transitions:", rec["transitions"], flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
