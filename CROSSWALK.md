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

## Integrity

Each result file was produced by a command whose inputs, outputs and script
digests were recorded in a signed provenance ledger (Ed25519). The ledger is
not published: it contains unrelated projects from the same workstation. What
is published is the manifest (SHA-256 per file), which lets any reader confirm
that the results here are the ones the manuscript was built from.
