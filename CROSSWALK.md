# Table and figure -> script -> output

| item | script | output |
|---|---|---|
| Table 1 (decomposition objects) | conceptual, no computation | - |
| Table 3 (ladder widths and coverage) | `cp_core_v2.py` | `results_ladder_cp_v2.json` |
| Table 4 (actions by threshold) | `cp_core_v2.py` | `results_stress_cp_v2.json` |
| Table 5 panel A (which pair) | `cp_select_v2.py` | `results_selection_pair_cp_v2.json` |
| Table 5 panel B (which cases) | `selection_safe_99.py` | panel B cache (200 draws, 33 cells) |
| Table 6 (three real cells) | `sharp_interval_v2.py` | sharp interval cells |
| Table 7 (confidence definition) | `table7_actions.py` | `results_table7.json` |
| Figure 1 (shared error mass) | conceptual, no computation | - |
| Figure 2 (identification fibre) | `sharp_interval_v2.py` | Table 6 cells |
| Figure 3 (information ladder) | `cp_core_v2.py` | `results_ladder_cp_v2.json` |
| Figure 4 (routing decisions) | `cp_core_v2.py` + `sharp_interval_v2.py` | stress + cell tables |
| Section 5.6 exact version | `hypergeom_cp.py` | `results_hypergeom.json` |
| Section 5.6 design weighting | `pps_variance.py`, `ipw_topgap.py` | `results_pps_variance.json`, `results_ipw_topgap.json` |
| Section 4.2 lower bound | `minimax_bound.py --minimax 50` | `results_minimax_strict_g50.json` |
| Section 4.5 refined interval (Table 12) | `fidelity_refine2.py` | `results_fidelity2.json` |
| Section 4.5 refinement table (S5) | `fidelity_refine2.py` | `results_fidelity_numbers.json` |
| Section 4.6 projection (Table 7) | `proj_region.py` | `results_projection.json` |
| Section 4.7 pair selection and stopping | `decisions.py` | `results_decisions.json` |
| Section 4.7 budget splits (Table 8) | `budget_certify.py` | `results_budget.json` |
| Table 10 (deferral baselines) | `baselines.py` | `results_baselines.json` |
| Table 11, Figure 5 | `l2d_variants.py` | `results_l2d_variants.json` |
| Figure 6, Section 6.8 | `scale_cohorts.py` | `results_scale_cohorts.json` |
| Sections 4.5-4.7 consistency | `theory_vs_code_v3.py` | `results_theory_vs_code_v3.json` |

## Integrity

Each result file was produced by a command whose inputs, outputs and script
digests were recorded in a signed provenance ledger (Ed25519). The ledger is
not published: it contains unrelated projects from the same workstation. What
is published is the manifest (SHA-256 per file), which lets any reader confirm
that the results here are the ones the manuscript was built from.
