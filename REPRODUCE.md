# Reproducing the numbers

Every number in the paper traces to one of the files in `results/`. This file
says which command produces which file.

## Step 0 - point the scripts at the data

Each script reads the prediction caches from one constant, for example

```python
CK = Path(r"C:\Users\...\histotutor\checkpoints")
```

Change that single line to the absolute path of `data/predictions/` in your
checkout. Nothing else in the scripts is machine-specific.

Python 3.13 was used, with numpy 2.3, scipy, scikit-learn and python-docx.
The console must be UTF-8 (the scripts call `sys.stdout.reconfigure`).

## Step 1 - core quantities

| command | output | what it is |
|---|---|---|
| `py -3 code/cp_core_v2.py` | `results_ladder_cp_v2.json`, `results_stress_cp_v2.json` | Table 3 (coverage and width by label budget), Table 4 (three actions by threshold) |
| `py -3 code/sharp_interval_v2.py` | 36-cell sharp interval table | Table 6, Figure 2 |
| `py -3 code/ladder_l3_realized.py` | `results_ladder_realized.json` | the normal-form comparison quoted in Sections 4.2 and 7.3 |

## Step 2 - selection and sampling

| command | output | what it is |
|---|---|---|
| `py -3 code/cp_select_v2.py` | `results_selection_pair_cp_v2.json` | Table 5 panel A (which pair) |
| `py -3 code/selection_safe_99.py` | panel B cache | Table 5 panel B (which cases), held at the naive form |
| `py -3 code/selection_pair.py` | `results_selection_pair.json` | the 95% variant of panel A |

## Step 3 - bounds and audit statistics

| command | output | what it is |
|---|---|---|
| `py -3 code/minimax_bound.py --minimax 50` | `results_minimax_strict_g50.json` | Section 4.2/7.3 width lower bound (one-sided grid, 50 points) |
| `py -3 code/two_point_bound.py` | `results_two_point_bound.json` | the two-point certificate that the paper reports as too loose |
| `py -3 code/hypergeom_cp.py` | `results_hypergeom.json` | Section 5.6 exact (hypergeometric) version |
| `py -3 code/pps_variance.py` | `results_pps_variance.json` | Section 5.6 design-weighted scoring, five arms in total |
| `py -3 code/ipw_topgap.py` | `results_ipw_topgap.json` | Section 5.6 inverse-probability weighting |

## Step 4 - audit and stability

| command | output | what it is |
|---|---|---|
| `py -3 code/stat_significance.py` | `results_stat_significance.json` | clustered standard errors, design effects, minimum detectable difference |
| `py -3 code/cohort_bootstrap.py` | `results_cohort_bootstrap.json` | case-level redraw of the 36 cells |
| `py -3 code/slide_ids.py` | `results_slide_ids.json` | evidence that no slide or patient identifier exists |
| `py -3 code/theory_vs_code_v2.py` | `results_theory_vs_code_v2.json` | 17 checks that the printed formulas match the delivered code |
| `py -3 code/conclusions_vs_data.py` | `results_conclusions_vs_data.json` | 39 checks that the sentences match the numbers |
| `py -3 code/coverage_check.py` | `results_number_coverage.json` | every numeric token in the text is traced to a result file |

## Step 4b - the sections added in this revision

| command | output | what it is |
|---|---|---|
| `py -3 code/fidelity_refine2.py` | `results_fidelity2.json` | Section 4.5: spending the unspent budget, 33 cells |
| `py -3 code/proj_region.py` | `results_projection.json` | Section 4.6: counts estimated from a validation set |
| `py -3 code/decisions.py` | `results_decisions.json` | Section 4.7: selecting the pair, reporting every pair, stopping early |
| `py -3 code/budget_certify.py` | `results_budget.json` | Section 4.7: five budget splits, family-wise error |
| `py -3 code/baselines.py` | `results_baselines.json` | Section 6.7: certificate vs confidence routing and deferral |
| `py -3 code/l2d_variants.py` | `results_l2d_variants.json` | Section 6.7: richer deferral models and risk-coverage |
| `py -3 code/scale_cohorts.py` | `results_scale_cohorts.json` | Section 6.8: 45 cells from four other modalities |
| `py -3 code/theory_vs_code_v3.py` | `results_theory_vs_code_v3.json` | 14 checks over Sections 4.5-4.7 |

The last three of these take minutes to an hour; `scale_cohorts.py` fits four
random forests per collection pair and `l2d_variants.py` refits six learners per
draw. Both print progress.

## Step 5 - expected values

The paper quotes, for 25/50/100/200 labels, coverage 0.997/0.997/0.998/0.999
and mean width 0.0325/0.0216/0.0143/0.0090 (Section 5.3), threshold actions
13/7/16 at zero threshold (Table 4), and a lower bound of
0.0181/0.0127/0.0084 with ratios 1.6/1.5/1.5 (Section 4.2). If your run
differs in the fourth digit, check the seed (`20261028`) and the sample size
truncation `min(k, m)`.
