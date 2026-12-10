# Reproducing the reported experiments

## Reproduce the coupling experiments

Run these commands from the repository root. Each invocation takes a new output directory.

### SidechainNet endpoint costs (Table 1)

Activate the [CPU environment](README.md#match-two-point-clouds) and prepare the [SidechainNet torsion pools](prepare/README.md#sidechainnet). Run the four slicing methods at batch sizes 256 and 512 with five subsampling seeds (0–4). Each method evaluates 128 candidate slices per batch. GeoSliM uses exact cyclic matching on the circle. The three linear baselines match the projected points by rank on the real line.

```sh
python src/run.py torsions --data-dir data --output outputs/torsions
```

The command writes 40 rows to `outputs/torsions/results.csv`. To find the corresponding row in the [Table 1 data](paper_results/table1_endpoint_costs.csv), match the batch size (`n` in the output, `batch_size` in the archive), `seed`, and the method name below.

| Output method | Archived method |
| --- | --- |
| `geoslim` | `GeoSliM` |
| `same_direction_linear` | `Same-slice-direction linear` |
| `periodic_linear` | `Periodic-linear` |
| `raw_linear` | `Raw-angle linear` |

Compare `excess_percent` in each output row with `excess_cost_percent` in the matched row. Both are percentages. [Table 1 aggregation rule](paper_results/README.md#per-seed-table-values)

## Timing and endpoint batches (Figures 2 and 5, Appendix G.2)

If you used the lightweight checkout, run `git sparse-checkout add replay_inputs/table6` to fetch the fixed inputs (about 768 MiB) before repeating the timing experiment. You can [plot the published measurements](README.md#plot-the-published-results) using the CSVs already in the lightweight checkout.

Use the [CUDA 12 experiment environment](README.md#experiment-environment) and one CPU thread per numerical library. The original measurements used an NVIDIA A100-SXM4 40 GB. The first command reproduces the batch size used in Figure 2. For Figure 5, run both commands on the same machine.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python src/run.py timing --device gpu --output outputs/timing
python src/run.py timing --size 16384 --device gpu --output outputs/timing-16384
```

Each output directory contains a `results.csv`. Its `backend` and `device` columns identify the JAX backend and device model for the run. Compare the six endpoint seeds (7300–7305) with the [archived batch measurements](paper_results/figures2_5_coupling_by_batch.csv). At dimension 1,024 the experiment uses 256 GeoSliM slices and 200 Sinkhorn iterations. The Sinkhorn regularizer is 0.05 in absolute units on the sphere and 0.05 times the batch mean cost on the torus.

For the six published seeds the default 8,192-point inputs are the original frozen float32 blocks in [replay_inputs/table6](replay_inputs/table6/exchange/manifest.json). At 16,384 the program retains each original block as a prefix and adds points from the seeded 100,000-point pools, in the same order as the timing experiment. To use an existing complete set of input files, supply `--endpoints-dir DIRECTORY`; filenames follow the manifest convention with the requested size. Regenerating sphere coordinates on a different backend can introduce floating-point differences.

On JAX 0.4.30 the endpoint generator uses partitionable Threefry. The sphere GeoSliM worker uses legacy Threefry both for the slice-pool key and for the Haar frames. The torus worker retains the partitionable key for the random-walk sampler.

Three warm calls follow a first call and a warm-up for each approximate method. The CSV reports the synchronized median in `seconds`, the first call and the individual warm durations. Each batch also writes a permutation archive and per-call checks. For Sinkhorn the timed call returns the hardened permutation and soft plan. The marginal error and OTT convergence flag are evaluated on that call’s plan outside the timed interval.

Exact solvers use the same float64 cost matrix definition. Both SciPy and POT are timed at 8,192 points, and POT at 16,384. The `seconds` field includes matrix construction, transfer, solve, permutation extraction and synchronization. The nested `solver_s` starts when the contiguous CPU matrix is ready and ends before extracting the permutation. For POT it includes allocating the two uniform weight vectors and collecting the solver warnings. The CSV includes the marginal, support and primal–dual checks. An entire two-size sweep yields 108 method–batch records. Wall times depend on the hardware and software environment.

### Plot new timing measurements

Run these commands in the [plotting environment](README.md#plot-the-published-results) after the corresponding timing runs. The 8,192-point CSV alone is sufficient for Figure 2.

If the plotted records identify different backends or device models, or if an older CSV lacks hardware information, the program issues a warning and writes the plots. The available hardware information is retained in `timing_plot_data.csv`.

```sh
python src/plot_paper_figures.py --timing-results outputs/timing/results.csv --output-dir outputs/new-fig2
python src/plot_paper_figures.py --timing-results outputs/timing/results.csv outputs/timing-16384/results.csv --output-dir outputs/new-fig2-and-5
```

Open `Fig2.pdf` in the first output directory, or `Fig2.pdf` and `Fig5.pdf` in the second. Each directory also contains `timing_plot_data.csv` with the measurements plotted. The program maps the run's `n`, `seed`, `seconds`, and `excess_percent` to batch size, endpoint seed, construction time in seconds, and excess cost in percent. It labels the POT solver “Exact assignment” and checks that each plotted method has one record for each of the six paper seeds on both manifolds.

## Train the flows

Use the [GPU experiment environment](README.md#experiment-environment). `--task` selects the dataset and its [configuration](configs/). `--method` selects the coupling used to construct training paths. The synthetic low-rank wrapped Gaussian (LRWG) task generates its inputs locally. Prepare the [SidechainNet or AG News inputs](prepare/README.md) before running the corresponding real-data task.

```sh
for method in geoslim sinkhorn independent; do
  python src/run.py flow --task lrwg --method "$method" --output "outputs/lrwg-$method"
done

for task in sidechain agnews; do
  for method in geoslim sinkhorn; do
    python src/run.py flow --task "$task" --method "$method" --data-dir data --output "outputs/$task-$method"
  done
done
```

Each command defaults to the GPU and seeds 42–46. To train one seed, add `--seed 42` and choose a fresh output directory. The paper configuration uses a batch of 1,024, six layers of width 512, and a ceiling of 500,000 updates. Each run saves the validation history, the selected checkpoint, its configuration, and the held-out metrics. The two torus tasks report empirical Wasserstein distance and the coordinate negative log-likelihood surrogate (coord-sNLL). The sphere task reports empirical Wasserstein distance. For evaluation alone, use the [released checkpoints](README.md#evaluate-the-published-checkpoints).

### Plot new training histories

After training the two methods for seeds 42–46 on a real-data task, activate the [plotting environment](README.md#plot-the-published-results). Install PyYAML to read the saved `config.yaml` files. The program checks the GeoSliM slice count before labeling the figures. Pass the parent output directory of each method. The two tasks can be plotted separately.

```sh
python -m pip install 'PyYAML>=6,<7'
python src/plot_paper_figures.py --flow-runs outputs/sidechain-geoslim outputs/sidechain-sinkhorn --output-dir outputs/new-sidechain-curves
python src/plot_paper_figures.py --flow-runs outputs/agnews-geoslim outputs/agnews-sinkhorn --output-dir outputs/new-agnews-curves
```

SidechainNet produces `Fig3a.pdf`. AG News produces `Fig3b.pdf` and `Fig4.pdf`. Each output directory also contains `validation_by_seed.csv` and `validation_means.csv`. The program reads each seed's `results.json` and `evaluation_history_*.csv`. It sums training time across all data passes before selecting the logged validation points. Figure 3a includes the initial validation baseline. The AG News panels start at the first logged update. The time curves use the shared time interval of the five seeds, and Figure 4 uses shared logged updates. [Averaging rules](paper_results/README.md#validation-learning-curves)

For Figure 3, compare training times on the same hardware within each dataset. The program warns if runs in the same panel report different backends or device models, or if a run lacks either field. It still writes the plots and records the available `backend` and `device` in `validation_by_seed.csv`.

## Time to the selected flow checkpoint (Tables 3 and 4)

The timer for `setup_s` starts before loading the data and stops when the initialized model's warm-up forward pass has synchronized. The evaluation history records this as `compile_time` on the first pass. For the checkpoint with the lowest validation W₂, `logged_hours_to_selected_checkpoint` sums setup, training through the selected pass and validation through the selected update, then divides by 3,600. Initial baseline and final test evaluations are outside this interval. `training_seconds` measures the full training loop. [Original components for all 20 real-data runs](paper_results/tables3_4_selected_time_components.csv)

## Circle solver validation (Table 6)

Run each command from the repository root and choose a new output directory for each run. Rows 1–3 used CPU float32 with JAX 0.8.2. Make a separate environment for these rows.

For the synthetic benchmarks in rows 1 and 3, `--device cpu` selects the CPU even if `JAX_PLATFORMS` is already set. The benchmark checks the requested device and input precision before timing. The `device` and `dtype` columns in `results.csv` record the device model and the actual input array type.

```sh
python3.12 -m venv .venv-circle
. .venv-circle/bin/activate
python -m pip install -r requirements-table6-cpu.txt
```

**Row 1, synthetic angles.** The uniform runs covered a larger grid. For the common comparison use sizes 128, 256, 512 and 1,024 and direction counts 16 and 64 for all three distributions. The original script uses vectorized exhaustive enumeration for the reference. It separately recomputes the realized cost of each returned permutation.

```sh
for distribution in random shifted clustered; do
  sizes=128,256,512,1024; directions=16,64
  if [ "$distribution" = random ]; then sizes=128,256,512,1024,2048; directions=1,16,64,128; fi
  python src/benchmark_circle_ot_solvers.py --device cpu --dtype float32 \
    --distribution "$distribution" --sizes "$sizes" --directions "$directions" \
    --seeds 0,1,2 --warmup 2 --repeat 10 --chunk-size 64 \
    --solvers coarse_refine,cyclic_chunked --reference-solver cyclic_vmap \
    --output-dir "outputs/table6/row1-$distribution"
done
```

To obtain the values printed in Table 6, first restrict `coarse_refine` to the common grid (four sizes, two slice counts). Within each distribution, average `matching_cost_abs_error_mean` over the three seeds in each cell, then take the largest of the eight cell means. The maxima are 3.10e-9 (uniform), 9.12e-10 (shifted) and 1.74e-8 (clustered). The archive distinguishes the [72 common-grid records](paper_results/table6_row1_synthetic_by_seed.csv) and [36 extra uniform-angle records](paper_results/table6_row1_random_extension.csv).

**Row 2, projected angles.** The two manifolds, three sizes and five seeds cover 3,840 directions. The first eight directions in each batch are also compared with SciPy (240 directions). The sparse sign directions here follow the original diagnostic.

```sh
JAX_PLATFORMS=cpu python src/validate_projected.py --manifolds sphere,torus \
  --sizes 128,256,512 --slices 128 --seeds 200,201,202,203,204 \
  --scipy-slices 8 --output-dir outputs/table6/row2
```

**Row 3, principal batch sizes.** The synthetic checks cover 1,152 directions. The projected checks cover 384 directions across 12 batches. Both use exhaustive shifts in chunks of 128. The original projected run preserved four aggregate records. The rerun also records the winning slice and the number of changed final assignments for each batch. [Original projected summaries](paper_results/table6_row3_projected_summary.json) · [Projected replay by batch](verification/table6_row3_projected_by_batch.csv) · [Synthetic replay by seed](verification/table6_row3_synthetic_replay.csv)

```sh
for distribution in random shifted clustered; do
  python src/benchmark_circle_ot_solvers.py --device cpu --dtype float32 \
    --distribution "$distribution" --sizes 1024,8192 --directions 64 --seeds 0,1,2 \
    --chunk-size 128 --solvers coarse_refine,cyclic_chunked --reference-solver cyclic_chunked \
    --output-dir "outputs/table6/row3-$distribution"
done
JAX_PLATFORMS=cpu python src/validate_principal.py --output-dir outputs/table6/row3-projected
```

**Row 4, large-batch replay.** If you used the lightweight checkout, run `git sparse-checkout add replay_inputs/table6` to fetch the fixed inputs (about 768 MiB). Use a separate Python 3.12 environment on a CUDA 12 host.

The driver checks original endpoint arrays against the manifest and independently verifies that the coarse-to-fine solution reproduces the archived endpoint cost in each batch. It writes per-candidate and per-batch comparisons. The original large-batch replay used an NVIDIA GeForce RTX 3060 on CUDA with JAX 0.11.0. The six sphere pools contain 512 Haar frames each. The six torus pools contain 128 directions each from the archived geometric-shell diagnostic. The timing and flow experiments use the random-walk torus sampler.

```sh
python3.12 -m venv .venv-replay
. .venv-replay/bin/activate
python -m pip install -r requirements-table6-replay.txt
JAX_PLATFORMS=cuda python src/replay_table6.py --output-dir outputs/table6/row4
```

The [candidate results](paper_results/table6_row4_by_slice.csv) and [batch results](paper_results/table6_row4_by_batch.csv) give the published reference for all 3,840 candidate comparisons and 12 final selections.

On an A100-SXM4 40 GB, the replay reproduced the same two discrepant sphere candidates, all 3,840 candidate-level disagreement counts and circular-cost differences, and the winning slice indices in all 12 batches. In each batch the two solvers returned identical final permutations on that device. All six torus endpoint costs passed the original receipt tolerance. The six recomputed sphere endpoint costs differed from the RTX 3060 receipts by up to 5.75e-6. The command saves all comparison records and returns a nonzero exit status for this mismatch. To run the torus subset alone, add `--law-ids torus_lrwg2lrwg`. [A100 comparison by batch](verification/table6_row4_a100_by_batch.csv) · [Compared outcomes](verification/table6_row4_a100_summary.json)
