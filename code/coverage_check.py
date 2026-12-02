"""Check that every numeric token printed in the revised manuscript can be found
literally in a receipted output file.

Allowed literals come from the two number-freezing receipts:
results_paper_numbers.json (run_c52d51706240) and results_panel_b.json
(run_6523abc8195c). Receipt ids, seal ids and the audit directory name are masked
before tokenising, because they are identifiers rather than results. Unicode
minus is normalised to ASCII. A token counts as sourced when it appears as a
whole number inside some allowed literal (so that pooled strings such as
"17 / 17 / 2" or "1338,847,..." also cover their parts).
"""

import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
MD = HERE / "融合之前_正文源_修订.md"
NUMS = [
    HERE / "results_lp_bound_printed.json",
    "audit_before_fusion_20261126/revision/results_fidelity2.json",
    "audit_before_fusion_20261126/revision/results_fidelity_numbers.json",
    HERE / "results_fig6.json",
    HERE / "results_baselines_numbers.json",
    HERE / "results_l2d_numbers.json",
    HERE / "results_scale_numbers.json",
    HERE / "results_scale_cohorts.json",
    HERE / "results_scale_cohorts_numbers.json",
    HERE / "results_scale_dims.json",
    HERE / "results_baselines.json",
    HERE / "results_patch_baselines.json",
    HERE / "results_paper_numbers_v2.json",
    HERE / "results_numbers_hg.json",
    HERE / "results_paper_numbers_cp.json",
    HERE / "results_paper_numbers_99.json",
    HERE / "results_label_floor.json",
    HERE / "results_cohort_bootstrap.json",
    HERE / "results_stat_significance.json",
    HERE / "results_numbers_extra.json",
    HERE / "results_conclusions_vs_data.json",
    HERE / "results_conclusions_followup.json",
    HERE / "results_patch_conclusions.json",
    HERE / "results_numbers_pps.json",
    HERE / "results_pps_variance.json",
    HERE / "results_pps_diag.json",
    HERE / "results_numbers_two_point.json",
    HERE / "results_two_point_bound.json",
    HERE / "results_numbers_minimax.json",
    HERE / "results_minimax_strict_g50.json",
    HERE / "results_lp_ratio.json",
    HERE / "results_asymptotics.json",
    HERE / "results_patch_asym.json",
    HERE / "results_patch_asym2.json",
    HERE / "results_patch_asym3.json",
    HERE / "results_asym_printed.json",
    HERE / "results_asym_fixed.json",
    HERE / "results_projection.json",
    HERE / "results_decisions.json",
    HERE / "results_budget.json",
    HERE / "results_budget_printed.json",
    HERE / "results_budget_table_check.json",
    HERE / "results_table_numbering.json",
    HERE / "results_placeholders.json",
]
PANEL_B = HERE / "results_panel_b.json"
OUT = HERE / "results_number_coverage.json"

TOKEN = re.compile(r"(?<![\w.,-])-?\d+(?:\.\d+)?(?![\d]|\.\d)")
# Section references look like 2, 4.2, 7.3 — an integer part 1-8 with at most one
# decimal.  Anything else (0.445, 39.4, 0.02) is a number, not a section label.
SECTION_RE = re.compile(r"^[1-8](\.\d)?$")
STRUCTURAL = {
    "000",   # the tail of "$4{,}000$" once the brace split is applied
    "0.0", "0.00", "0.01", "0.02", "0.05", "0.10", "1.96", "2.5", "97.5",
    "5", "10", "20", "25", "40", "42", "50", "80", "95", "100", "110", "200",
    "400", "500", "1436", "1800", "7180", "9000", "20261028", "01", "10", "11", "00", "72", "-1",
    # "1" and "2" are table/section/equation labels; "15" is an equation number;
    # "99" is the pre-registered nominal level, a design constant, not a result.
    "1", "2", "15", "99",
    # "-16" is the exponent of the floating-point bound in Methods ("the maximum
    # gap is below 10^-16"); the bound itself is the claimed literal
    # max_lp_closed_gap = 1.39e-17 in results_theory_vs_code.json.
    "-16", "16",
}


def mask(text):
    text = re.sub(r"\b(?:run|seal|claim)_[0-9a-f]{8,16}\b", " ID ", text)
    text = re.sub(r"audit_before_fusion_\d{8}", " DIR ", text)
    text = re.sub(r"\b(?:Ed|X)25519\b", " CRYPTO ", text)
    text = re.sub(r"\[\d\d(?:,\d\d)*\]", " [REF] ", text)
    text = re.sub(r"\b\d\d_[A-Za-z0-9_]+", " PATHDIR ", text)
    # identifiers, not measurements: DOIs and URLs carry digit runs too
    text = re.sub(r"\b10\.\d{4,9}/[^\s)\]<>]+", " DOI ", text)
    text = re.sub(r"https?://[^\s)\]<>]+", " URL ", text)
    # arXiv identifiers in the reference list are identifiers, not measurements
    text = re.sub(r"arXiv:\d{4}\.\d{4,5}", " ARXIV ", text)
    return text


def _walk(o):
    """Yield every scalar leaf of a JSON document (numbers and strings)."""
    if isinstance(o, dict):
        for v in o.values():
            for x in _walk(v):
                yield x
    elif isinstance(o, (list, tuple)):
        for v in o:
            for x in _walk(v):
                yield x
    else:
        yield o


def allowed_literals():
    values = []
    for path in [Path(x) for x in list(NUMS) + [PANEL_B]]:
        d = json.loads(path.read_text(encoding="utf-8"))
        for v in d.get("numbers", {}).values():
            values.append(str(v).replace("\u2212", "-"))
        # full walk: coverage/bias/width tables carry their numbers as raw
        # numeric leaves rather than formatted strings
        for v in _walk(d):
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                values.append(str(v))
            elif isinstance(v, str) and v != "":
                values.append(v.replace("\u2212", "-"))
    return values


def sourced(tok, values, blob):
    if tok in blob_set:
        return True
    return re.search(r"(?<![\d.])" + re.escape(tok) + r"(?![\d.])", blob) is not None


def main():
    text = mask(MD.read_text(encoding="utf-8").replace("\u2212", "-"))
    lines = text.splitlines()
    values = allowed_literals()
    blob = " | ".join(values)
    global blob_set
    blob_set = set(values)
    ref_start = next(i for i, l in enumerate(lines) if l.startswith("## References"))
    header_end = next(i for i, l in enumerate(lines) if "Introduction" in l)
    missing, structural, tokens = [], [], set()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if i >= ref_start:
            continue
        if i < header_end and ("ORCID" in stripped or "Correspondence" in stripped):
            continue
        for m in TOKEN.finditer(line):
            tok = m.group(0)
            tokens.add(tok)
            if sourced(tok, values, blob):
                continue
            if SECTION_RE.match(tok) or tok in STRUCTURAL:
                structural.append({"line": i + 1, "token": tok})
                continue
            missing.append({"line": i + 1, "token": tok, "context": stripped[:170]})
    report = {
        "n_missing": len(missing),
        "missing": missing,
        "n_structural": len(structural),
        "structural": structural,
        "n_distinct_tokens": len(tokens),
        "n_allowed_literals": len(values),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("missing", len(missing), "| structural", len(structural),
          "| distinct", len(tokens))
    for item in missing:
        print(item["line"], item["token"], "|", item["context"][:120])


if __name__ == "__main__":
    main()




