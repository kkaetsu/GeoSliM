# Numerical results for the GeoSliM paper

The files below contain the measurements for Figures 2–5 and Tables 1–4 and 6 of the [GeoSliM paper](https://arxiv.org/abs/2612.01362v1), the solver checks in Appendix G.2, and the LRWG stopping records in Appendix H.1. Figure 1 illustrates the method, and Table 5 lists the experimental settings. The records preserve the precision available in each source. The authors release these numerical results under [CC BY-NC 4.0](../LICENSE).

## Per-seed table values

| File | Observations | How to reproduce the table |
| --- | --- | --- |
| [Table 1 – endpoint costs](table1_endpoint_costs.csv) | Four slicing methods, two batch sizes, seeds 0–4 (40 rows) | Group `excess_cost_percent` by method and batch size. |
| [Table 2 – synthetic torus flows](table2_lrwg_test_metrics.csv) | Three RCFM methods on the LRWG-to-LRWG task, seeds 42–46 (15 rows) | Group `test_coord_snll` and `test_w2` by method. |
| [Tables 3 and 4 – real-data flows](tables3_4_real_data_test_metrics.csv) | Two methods on SidechainNet and AG News/BGE, paired seeds 42–46 (20 rows) | For Table 3, group test metrics and logged hours by dataset and method. For Table 4, pair the AG News/BGE rows by seed and subtract the hardened Sinkhorn test W₂ from the GeoSliM test W₂ before rounding. |

Tables 1–3 report the arithmetic mean and sample standard deviation across five seeds (denominator 4). In Table 1, `excess_cost_percent` equals `100 * (coupling_cost - empirical_ot_cost) / (independent_cost - empirical_ot_cost)`. The independent reference is the expected cost of a uniformly random pairing on the same batch.

For Tables 2–4, `selected_step` is the update with the lowest recorded validation W₂ in that run. The test metrics were evaluated at that checkpoint. The empty `test_coord_snll` entries for AG News/BGE correspond to the paper’s W₂-only evaluation. The column `logged_hours_to_selected_checkpoint` includes setup, training, and periodic evaluation through the selected update. All 20 rows can be reconstructed from the [original component times](tables3_4_selected_time_components.csv).

### Check one Table 1 entry

Run this from the repository root with Python. For GeoSliM at batch size 256 it prints `27.81 ± 1.71%`, the mean and sample standard deviation over five seeds. The CSV already expresses excess cost as a percentage.

```sh
python3 - <<'PYTHON'
import csv
from statistics import mean, stdev

with open("paper_results/table1_endpoint_costs.csv", newline="") as file:
    values = [
        float(row["excess_cost_percent"])
        for row in csv.DictReader(file)
        if row["method"] == "GeoSliM" and row["batch_size"] == "256"
    ]

assert len(values) == 5
print(f"{mean(values):.2f} ± {stdev(values):.2f}%")
PYTHON
```

### LRWG early stopping (Appendix H.1)

The Table 2 CSV also gives `early_stopped` and `final_step` for all 15 runs. Four of five GeoSliM runs stopped early, as did all five runs for each baseline. GeoSliM seed 45 reached the 500,000-update cap and used the checkpoint at update 462,512 for testing. The flags, steps, and validation W₂ values come from the original per-run experiment records. [Run outcomes](table2_lrwg_test_metrics.csv) · [Validation history by seed](appendix_h1_lrwg_validation_by_seed.csv)

The history contains 15 initial evaluations at step 0 and 276 scheduled evaluations. Within each method and seed, the first scheduled evaluation occurs at update 12,512 and the first monitored evaluation at 112,512. To recover the stopping decision, track the lowest W₂ across all evaluations. On rows marked `early_stop_monitored`, reset the counter on a new minimum and otherwise increment it. The run stops when the counter reaches five. The `data_pass` column counts completed passes through the training data.

The AG News/BGE training records and checkpoint files for seeds 42–44 come from the June 2026 three-seed run. Seeds 45–46 come from the October extension. The [checkpoint manifest](../checkpoints/manifest.csv) matches every file to its selected update and includes a SHA-256 digest for verification after download.

## Validation learning curves

[Per-seed observations](figures3_4_validation_by_seed.csv) give the optimizer step, cumulative training-loop time in hours, and validation W₂ at each plotted evaluation. SidechainNet contributes 410 observations, including step 0. AG News/BGE contributes 400. The same AG News/BGE observations appear in Figures 3b and 4. The time axis in Figure 3 excludes initial compilation and periodic evaluation.

The [mean-curve CSV](figures3_4_validation_means.csv) gives the five-seed mean at each horizontal coordinate. Use `cumulative_training_hours` for Figures 3a and 3b and `step` for Figure 4.

| Figure | How the plotted values are computed |
| --- | --- |
| 3a · SidechainNet | For each method, linearly interpolate the five runs onto 180 equally spaced times over their shared time range. The band is the mean ± `band_sample_sd`, the sample standard deviation at that time. |
| 3b · AG News/BGE | Apply the same interpolation and averaging on a grid of 160 times per method. Only the individual curves and the mean are plotted. |
| 4 · AG News/BGE | Average the five runs at each of the 40 shared logged updates. Divide `step` by 1,000 to use the horizontal scale shown in the figure. |

## Coupling cost and construction time

The [batch-level timing and cost CSV](figures2_5_coupling_by_batch.csv) contains 108 observations from the original experiments. Each row identifies the manifold, method, batch size, and endpoint seed. Both sizes use the same six endpoint seeds (7300–7305). The larger batches extend the smaller batches. The torus GeoSliM rows use the random-walk slice law at both sizes.

| Manuscript result | How to reconstruct it |
| --- | --- |
| Figure 2 | Select `batch_size = 8192` and the Independent, GeoSliM, Hardened Sinkhorn, and POT rows. The legend calls POT “Exact assignment.” Group by manifold and method. Use mean `construction_seconds` on the horizontal axis and mean `excess_cost_percent` on the vertical axis. Both error bars give one sample standard deviation across the six batches. |
| Figure 5 | Use the same four methods at both batch sizes. For each method and manifold, plot mean excess cost and mean construction time against batch size, with the same six-batch sample standard deviations. |
| Appendix G.2 | `construction_seconds` covers end-to-end construction. For SciPy and POT, `solver_seconds` records the assignment step on the precomputed cost matrix. The SciPy measurements cover the comparison at 8,192 endpoints. All times in the CSV are in seconds. |

For each approximate method, `construction_seconds` is the median of the three recorded warm calls. The CSV also gives the first-call time and all three warm-call times. The exact solvers have one timed call per batch. Blank fields indicate timings outside that solver’s protocol.

### Solver validation (Appendix G.2)

Each of the 108 timing rows has a validation row with the same manifold, batch size, batch index, endpoint seed, and method. Its `permutation_key` identifies the array in the NumPy archive. Entry `p[i]` is the zero-based target index paired with source index `i`. For batch size `N`, test the returned pairing with `np.array_equal(np.sort(p), np.arange(N))`. [Validation by batch](appendix_g2_coupling_validation.csv) · [Returned permutations](appendix_g2_permutations.npz)

Compare `scored_cost` with `float64_check_cost` using the recorded absolute tolerance. For POT and SciPy, these are the mean assigned cost in the dense matrix and the cost evaluated directly on the endpoints. For the 12 torus GeoSliM runs, they are the selected random-walk candidate’s GPU score and its NumPy float64 check. For the other approximate-method runs, they are the original float64 score and the independent float64 audit of the saved permutation. All 108 checks passed.

The 24 POT records give the convergence code and warnings, the number of nonzero plan entries, the maximum absolute marginal error, the minimum reduced cost, and the primal and dual costs. Each solve returned code 1 with no warnings, exactly `N` nonzero entries, and zero marginal error. The solver’s tolerance for dual feasibility and the absolute primal–dual gap was `1e-8 * max(1, max(cost matrix), abs(primal_cost))`. All 24 records satisfy `min_reduced_cost >= -1e-8` and `abs(primal_dual_gap) <= 1e-8`. [POT diagnostics by batch](appendix_g2_pot_diagnostics.csv)

For hardened Sinkhorn, the batch validation CSV also records the largest scaled marginal error of the soft plan over five calls and how many calls OTT marked as converged. The error is `N` times the largest absolute row or column marginal error. All 24 runs met the residual threshold of `1e-4`. OTT marked zero calls as converged under the 200-iteration budget. The permutation check applies to the one-to-one coupling returned after hardening.

## Circle solver validation

Table 6 compares the deployed coarse-to-fine circle solver with exhaustive cyclic shifts. The files retain the level of detail available from each original check.

| Table 6 row | Archived measurements and calculation |
| --- | --- |
| 1 · Synthetic angles | The [72 seed-level records](table6_row1_synthetic_by_seed.csv) cover three distributions, four batch sizes, two slice counts, and three seeds. For each distribution, average `mean_abs_realized_cost_difference` over the three seeds within each size and slice count, then take the largest of the eight cell means. |
| 2 · Projected angles | The [six original cell summaries](table6_row2_projected_by_cell.csv) pool seeds 200–204 for each manifold and size. Each covers 640 directions against exhaustive shifts and 40 against SciPy. Multiply the disagreement fractions by 100 for the reported percentages. The largest relative cost error reported in the table is the maximum of the six cell means. |
| 3 · Principal batch sizes | The September 2, 2026 CPU run produced [per-seed synthetic timings and returned-cost errors](table6_row3_synthetic_by_seed.csv), [synthetic summaries for both solvers](table6_row3_synthetic_summary.csv), and [four projected-angle summaries](table6_row3_projected_summary.json). These records were recovered from the original execution output. They cover 1,152 synthetic and 384 projected directions at batch sizes 1,024 and 8,192. |
| 4 · Large-batch replay | The [3,840 candidate comparisons](table6_row4_by_slice.csv) record how many assignments changed and the two circular costs. Join them to the [12 batch records](table6_row4_by_batch.csv) by `cell_id` to check the selected slice and final permutation. Two sphere candidates had different assignments. All circular costs matched, and all 12 final permutations agreed. |

For row 3, the synthetic summaries give zero mean matching disagreement and zero returned-cost error in every cell. The separate `matching_cost_abs_error_mean_mean` field compares a cost recomputed from the permutation with the exhaustive solver’s returned scalar. Its small floating-point differences are identical for the two solvers. The original projected summaries give zero maximum assignment disagreement and zero maximum realized-cost difference in each cell. The original run retained those summaries. A subsequent rerun directly compared the final assignments and winning slice indices for all 12 projected batches. [Projected replay by batch](../verification/table6_row3_projected_by_batch.csv)

The [36 additional uniform-angle seed records](table6_row1_random_extension.csv) extend the 72 common-grid records in row 1. [Replay commands for Table 6](../REPRODUCTION_NOTES.md) · [Selected checkpoints](../checkpoints)

[Plot the archived results](../README.md#plot-the-published-results) · [Plot new timing results](../REPRODUCTION_NOTES.md#plot-new-timing-measurements) · [Plot new training histories](../REPRODUCTION_NOTES.md#plot-new-training-histories) · [Find another paper figure or table](../README.md#paper-figures-and-tables)
