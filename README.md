# Certifying routing gain under partial identification

**Same four counts, different gains.** On one real cell the gain of a fixed
model-switching rule is anywhere in `[-0.0366, +0.0536]` — the unlabeled counts
do not pin it down. This repository contains the code and derived data behind
that statement: a sharp identification interval, finite-label audits that keep
their nominal coverage, and a linear-program lower bound on any procedure's width.

[![Preprint](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.24620679-b3266b)](https://doi.org/10.5281/zenodo.24620679)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24599058-1f6feb)](https://doi.org/10.5281/zenodo.24599058)
[![Licence: MIT](https://img.shields.io/badge/code-MIT-2ea44f)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-2ea44f)](LICENSE-DATA.md)

Preprint: *Certifying Routing Gain under Partial Identification: Sharp
Intervals, Finite-Label Audits, and a Linear-Program Lower Bound* —
archived at <https://doi.org/10.5281/zenodo.24620679>. The code and derived
results in this repository are archived at
<https://doi.org/10.5281/zenodo.24599058>.

## Thirty-second check

```
py -3 -m pip install -r requirements.txt
py -3 code/quickstart.py
```

It rebuilds one cell from the raw prediction cache and prints

```
switch set m         625
D = m/n              0.08705
qA, qB, qAB          0.9936  0.0096  0.0032
sharp interval       [0.0710, 0.0870]
realized gain        +0.0857
CP at k=25           width 0.0280   coverage 1.0000  (400 draws)
```

then checks `m`, `D` and the realized gain against `results/` and exits non-zero
if they disagree. No downloads, no training: the caches ship with the repo.

## What is here

| path | content |
|---|---|
| `code/quickstart.py` | one cell end to end, with self-check against the stored results |
| `code/` | theory and experiment code: sharp intervals, LP lower bound, finite-label CP audits, selection designs, significance |
| `data/predictions/` | three prediction caches (out-of-fold predictions, confidences, labels) |
| `results/` | the JSON files every manuscript number is read from |
| `paper/manuscript.pdf` | the manuscript as a PDF — read this one; it renders everywhere |
| `paper/manuscript.md` | Markdown source of the same text. GitHub shows its LaTeX (`$q_A$`, `rac`, `$$…$$`) as plain text, which looks garbled; that is a renderer limitation, not a broken file |
| `paper/manuscript.docx`, `paper/supplement.docx` | Word versions of the manuscript and its supplement |
| `REPRODUCE.md` | script -> table/figure map and the commands |
| `CROSSWALK.md` | table or figure -> script -> output file |
| `manifest.json` | SHA-256 of every file |

## What the code answers

- **Sharp interval.** `code/sharp_interval_v2.py` — closed-form endpoints of the
  identification interval, cross-checked against an independent linear program on
  all 36 cells (max gap 1.39e-17) and against an explicit table construction
  (max re-marginalisation error 2.22e-16).
- **Labelled audits.** `code/cp_core_v2.py`, `code/ladder_l3_realized.py` —
  Clopper–Pearson on the two indicator arms with a four-tail budget; coverage
  0.997/0.997/0.998/0.999 at 25/50/100/200 labels, no degenerate draws.
- **Lower bound.** `code/minimax_bound.py`, `code/two_point_bound.py` — linear
  program and Le Cam certificates on the width any 95% procedure must pay; the
  finite-label interval sits at 1.6/1.5/1.5 times that bound.
- **Routing policy.** `code/table7_actions.py`, `code/selection_pair.py` — the
  deploy/reject/audit decision rule and the selection designs behind Table 5.
- **Spending the unused budget.** `code/fidelity_refine2.py` — the
  Clopper-Pearson interval is exact but not efficient: in every cell it leaves
  part of its own error budget unspent. Refining the rejection sets shrinks all
  33 cells (median ratio 0.806, best 0.173) with coverage unchanged at 0.9923.
- **Any budget split.** `code/budget_certify.py` — the family-wise guarantee does
  not depend on how the total budget is divided, including splits chosen after
  reading the labels; five allocations are simulated, worst family-wise error
  0.0005 against a nominal 0.05.
- **Learning-to-defer baselines.** `code/baselines.py`, `code/l2d_variants.py` —
  the certificate against confidence routing, logistic deferral, gradient
  boosting, an MLP and ridge, at matched label budgets, plus risk-coverage curves.
- **Other modalities.** `code/scale_cohorts.py` — 45 further cells from four
  further MedMNIST collections, same pipeline, no change to the rule.

## What is NOT here

Raw pathology images. The paper uses two public collections, NCT-CRC-9k and
CRC-VAL-HE-7K (the latter also via its PathMNIST 28px rendering, which is the
same images, not a third cohort). Both are third-party benchmarks with their own
terms — download them from the original sources. Everything here is derived.

No patient identifiers appear anywhere: the source caches carry only per-patch
synthetic names.

## Licence and citation

Code MIT, derived data and results CC BY 4.0, upstream collections their own
terms. If you use this, please cite the preprint (`CITATION.cff`).
