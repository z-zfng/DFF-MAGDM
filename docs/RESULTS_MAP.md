# Results map

Paths are relative to the repository root. Table and figure numbers follow the manuscript. Run the relevant experiment to regenerate detailed outputs not stored in this archive.

| Item | Data or source |
| --- | --- |
| Table 1: State and process representations | `matlab/production/solve_cell_paper_data.m` |
| Table 2: Criteria and weights | `data/input/data/smartgrid_2025_source_frozen.mat`; `data/input/results/scenario_weights.csv` (baseline) |
| Table 3: Operators and parameters | `experiments/aggregation/run_periodwise_operator_extension.m`; `results/aggregation/external_comparison.csv` |
| Table 4: Collective decision matrices | `results/decision/core_108_nodes.csv` |
| Table 5: Ideal reference selection | `results/decision/core_108_nodes.csv`; `results/decision/baseline_ideal_27_nodes.csv`; baseline weights |
| Table 6: Ideal distances and ranking | `results/decision/baseline_distance_108_cells.csv`; `results/decision/baseline_scores.csv` |
| Table 7: Aggregation performance | `results/aggregation/external_comparison.csv` |
| Table 8: Coordination variants | `results/aggregation/all_method_summary.csv`; `results/aggregation/all_cell_metrics.csv` |
| Table 9: Method characteristics | Published methods and the proposed method; literature comparison |
| Figures 1–4 | Method illustrations; no experimental data |
| Figures 5–6: Aggregation and coordination | `results/aggregation/` |
| Figure 7: Ranking comparison | `data/reference_rankings.csv`; published static rankings and MATLAB dynamic rankings |
| Figures 8–9: Weight sensitivity | `results/decision/scenario_weights.csv`, `decision_scenarios.csv`, `family_summary.csv` |
| Figure 10: Input perturbation | `results/input_perturbation/` |
| Figure 11: Decision difference | `results/decision/baseline_A4_A3_attribution.csv`, `attribution_*.csv` |
| Temporal information ablation | `results/temporal_ablation/`; `experiments/temporal_ablation/` |

The main operator settings are SS delta = -2, Dombi theta = 1, Aczel–Alsina theta = 2, and GFFHM p = q = 1. Additional parameter settings are retained in `parameter_sensitivity_summary.csv`.
