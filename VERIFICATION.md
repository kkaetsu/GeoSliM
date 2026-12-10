# Reproduction checks

## Matcher regression tests

Set up and activate the [CPU environment](README.md#match-two-point-clouds). The lightweight checkout includes `tests/`. If you previously omitted it from a sparse checkout of this version, run `git sparse-checkout add tests`.

Run the tests from the repository root.

```sh
PYTHONPATH=src JAX_PLATFORMS=cpu python -m unittest discover -s tests -v
```

The tests check that the torus and sphere matchers reject inputs with different point counts or coordinate dimensions, and that the sphere matcher recovers a known permutation.

## Endpoint-cost table

A fresh run on the fixed SidechainNet General and Pre-Pro pools reproduced all eight entries in the paper's torsion-angle table, including the sample standard deviations. Each cell below is the normalized empirical-OT excess cost in percent across seeds 0–4, with 128 candidates per method.

| Method | N = 256 | N = 512 |
| --- | ---: | ---: |
| GeoSliM | 27.81 ± 1.71 | 27.40 ± 1.86 |
| Periodic-linear | 37.75 ± 1.83 | 37.77 ± 2.46 |
| Raw-angle linear | 45.68 ± 3.47 | 47.83 ± 2.80 |
| Same-slice-direction linear | 51.22 ± 5.20 | 52.93 ± 2.90 |

The SidechainNet preparation program was also run directly on the official CASP12 thinning-30 pickle. It reconstructed both residue pools (1,925 General and 1,783 Pre-Pro), including residue identities and angles, and all three 512-dimensional window arrays (7,302 training, 901 validation and 923 test windows). The arrays matched the experiment caches element for element.

## Standalone smoke tests

On 4 December 2026, standalone copies of this repository completed all seven training, ODE generation and evaluation runs on a local CPU (Python 3.11.13) and an NVIDIA A100-SXM4 40 GB (Python 3.10.17). Both environments used JAX 0.4.30. The synthetic LRWG test ran independent pairing, hardened Sinkhorn and GeoSliM. The SidechainNet and AG News tests each ran hardened Sinkhorn and GeoSliM.

Both environments passed with the default generated fixtures and with real inputs. The real-data checks used 512-dimensional SidechainNet windows and 1,024-dimensional BGE embeddings from the paper's AG News Business and Sports splits. The AG News test started from the saved embeddings.

The timing test ran GeoSliM, independent pairing, hardened Sinkhorn, SciPy assignment and POT assignment on both synthetic distributions with 16 endpoints per side. The flow tests used a batch of eight, two optimizer updates and an eight-point held-out evaluation. Checks covered finite losses and test Wasserstein distances, finite torus coord-sNLL, readable checkpoint outputs, and generated samples on the prescribed manifold. The small runs check execution. The paper's full training budgets and GPU timing measurements are separate.

## Release checks on 7 December 2026

In a fresh Python 3.11 environment, the seven CPU smoke flows passed. Evaluating the saved LRWG smoke checkpoint independently reproduced both held-out metrics exactly. The timing smoke recorded individual warm calls, synchronized end-to-end and solver-only times, valid permutations, POT certificates and per-call Sinkhorn residuals for both manifolds.

With the pinned AG News preprocessing dependencies, a small run loaded the pinned dataset and model snapshots, encoded both classes and wrote all six arrays. The first four embeddings of each class in each of the training, validation and test splits (24 vectors) agreed with the original cache to within 2.52e-7 per coordinate. The full published test cache contains 1,900 examples per class.

On the A100, we evaluated all 35 released checkpoints with the paper's held-out data, ODE solver settings and seeds. All 35 test W₂ values and all 25 torus coord-sNLL values matched the archived seed-level values exactly. The original training histories also reproduced the selected update for all 35 models and the logged hours to that update for all 20 real-data runs. [Checkpoint replay by seed](verification/heldout_checkpoint_replay.csv) · [Recorded time components](paper_results/tables3_4_selected_time_components.csv)

With JAX 0.8.2 on CPU, the 72 common-grid seed records in Table 6 row 1 reproduced both the archived mean disagreement and mean absolute realized-cost discrepancy. For row 2, all six comparison metrics in each of the six archived cells matched, including the 3.017578125% sphere disagreement with SciPy at 256 endpoints. All five quantitative figure panels rendered from the released CSVs with Matplotlib 3.10.0.

For Table 6 row 3, we reran the CPU float32 comparison on the A100 VM with JAX 0.8.2. The coarse-to-fine and exhaustive solvers agreed on the assignment and the returned circular cost for all 1,152 synthetic directions and all 384 directions projected from sphere and torus samples. In each of the 12 projected batches, both solvers selected the same slice and returned the same final permutation. The synthetic rerun used one timed repeat to check the numerical results. The paper's timings come from the original runs. [Synthetic comparisons by seed](verification/table6_row3_synthetic_replay.csv) · [Projected comparisons by batch](verification/table6_row3_projected_by_batch.csv)

All seven smoke flows completed on the A100 using synthetic LRWG data and the SidechainNet and AG News experiment caches. The public timing code reproduced the published GeoSliM permutation for each of the 24 frozen sphere and torus batches at 8,192 and 16,384 endpoints. For seed 7300 the public extension procedure also regenerated the 16,384-point inputs in both geometries with zero coordinate differences. Re-scoring the 60 saved permutations at 8,192 on the bundled arrays gave a maximum absolute cost difference below 4.6e-12. [Per-batch replay checks](verification/timing_permutation_replay.csv)

For Table 6 row 4, the A100 reproduced the published assignment-disagreement counts and the differences in circular cost between the two solvers for all 3,840 candidates. The winning slice indices matched the original records in all 12 batches. The two solvers also returned the same final permutation in each batch on the A100. All six torus endpoint costs met the original RTX 3060 tolerance. The six sphere endpoint costs exceeded that tolerance, with a largest absolute difference of 5.742e-6. [A100 summary](verification/table6_row4_a100_summary.json) · [Batch comparisons](verification/table6_row4_a100_by_batch.csv) · [Candidate comparisons](verification/table6_row4_a100_by_slice.csv)

## Public examples and figure inputs (10 December 2026)

The CPU matching example returned target indices `[1, 2, 0]` and mean squared geodesic distance `0.02`. A separate Python 3.11 encoder environment on macOS encoded four AG News articles per class and split on CPU using the cached, pinned dataset and model. The six output arrays each contained four 1,024-dimensional unit vectors.

For Figures 3 and 4, we read the original training histories for all 20 real-data runs, with their saved run metadata expressed in the release format. All 810 per-seed validation points matched the plotted observations. The 760 mean-curve points agreed with the archive to within `1e-13` in validation W₂. For Figures 2 and 5, we supplied the archived timing measurements using the output column names of `run.py timing` and checked all 96 plotted method–size–seed–manifold records. This checks conversion and plotting using the original measurements. The [rerun instructions](REPRODUCTION_NOTES.md) give the commands for collecting new measurements.
