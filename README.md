# GeoSliM

Code and experimental results for *Circularly Sliced Transport Couplings for Riemannian Flow Matching* by Kento Kaetsu, Noboru Isobe, and Masaaki Imaizumi. [Paper on arXiv](https://arxiv.org/abs/2612.01362)

GeoSliM pairs source and target samples on each circular slice, then selects the pairing with the lowest mean squared geodesic distance on the original manifold. This repository contains the sphere and flat-torus experiments, including the couplings used to train Riemannian conditional flow matching (RCFM) models.

- **Check a paper result.** [Look up a figure or table](#paper-figures-and-tables), [plot the stored measurements](#plot-the-published-results), or [reconstruct a Table 1 entry](paper_results/README.md#check-one-table-1-entry).
- **Try GeoSliM on CPU.** [Match two point clouds](#match-two-point-clouds) or [check the full pipeline on small inputs](#run-a-small-end-to-end-example).
- **Evaluate a trained flow.** [Choose a checkpoint](#evaluate-the-published-checkpoints) by task, coupling method, and seed.

<a id="regenerate-the-figures-and-table-6"></a>

## Plot the published results

This lightweight checkout includes the code and CSVs for plotting the published results, along with the settings for the small CPU example below. If you already have the repository, skip to the Python commands below.

```sh
git clone --branch v1.0.2 --depth 1 --filter=blob:none --sparse https://github.com/kkaetsu/GeoSliM.git
cd GeoSliM
git sparse-checkout set src paper_results configs prepare tests
```

This checkout pins the code to `v1.0.2`. Follow the [online README](https://github.com/kkaetsu/GeoSliM#readme) for the current instructions. To check out the original paper release, use `--branch v1.0.0` in the command above. From the repository root, install pandas and Matplotlib and generate the figures on CPU.

```sh
python3.11 -m venv .venv-plots
. .venv-plots/bin/activate
python -m pip install 'pandas>=2,<3' 'matplotlib==3.10.0'
python src/plot_paper_figures.py --output-dir outputs/figures
```

Open `outputs/figures/Fig2.pdf` to see coupling construction time and endpoint cost on the sphere and torus. The same command writes the learning curves (`Fig3a.pdf`, `Fig3b.pdf`, `Fig4.pdf`) and the batch-size comparison (`Fig5.pdf`). Choose a new output directory each time. [Plotting code](src/plot_paper_figures.py) · [Measurements and aggregation rules](paper_results/README.md)

If you later need the full experiment files, run `git sparse-checkout disable` in the lightweight checkout. For plots from new measurements, use the [timing-to-figure commands](REPRODUCTION_NOTES.md#plot-new-timing-measurements) or the [training-history-to-figure commands](REPRODUCTION_NOTES.md#plot-new-training-histories).

## Match two point clouds

Start with the [lightweight checkout](#plot-the-published-results) or a full clone. From the repository root, set up the CPU environment once.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Use two arrays `x` and `y`, both of shape `(N, 2)`. Each row represents one point on the flat two-dimensional torus, with both angles in radians. GeoSliM draws `L` circular slices and returns a permutation `p` that pairs source point `x[i]` with target point `y[p[i]]`. This example calls the same random-walk matcher as the torus experiments. [Matcher](src/rw_matching.py)

```sh
PYTHONPATH=src JAX_PLATFORMS=cpu python - <<'PYTHON'
import jax.numpy as jnp
from measurement import score
from rw_matching import timed_walk

x = jnp.array([[0.2, 0.3], [2.2, 2.0], [4.1, 4.3]])
y = jnp.array([[4.2, 4.4], [0.3, 0.4], [2.3, 2.1]])
L = 8
p = timed_walk(x, y, seed=42, count=L)
print("Target indices:", p.tolist())
print("Mean squared geodesic distance:", round(score("torus", x, y, p), 4))
PYTHON
```

The target indices are `[1, 2, 0]`, and the mean squared geodesic distance is `0.02`.

For points on a sphere, use two arrays of shape `(N, D)` with one unit vector per row. The sphere matcher also pairs `x[i]` with `y[p[i]]`. The string `"sphere_vmf2vmf"` is the experiment label used to derive the random key for the slices. The helper `geoslim_call` returns a function so the experiments can time the matching step. Call `match()` to obtain the permutation. [How the experiments call the sphere matcher](src/timing.py#L133-L146) · [Sphere matcher](src/strategies/geodesic_slice_sd.py)

```sh
PYTHONPATH=src JAX_PLATFORMS=cpu python - <<'PYTHON'
import jax.numpy as jnp
from timing import geoslim_call

x = jnp.eye(3)
y = x[jnp.array([2, 0, 1])]
match = geoslim_call("sphere", "sphere_vmf2vmf", x, y, seed=42, slices=8)
print(match().tolist())  # [1, 2, 0]
PYTHON
```

Both matchers raise `ValueError` if the source and target shapes differ. [Run the CPU regression tests](VERIFICATION.md#matcher-regression-tests)

## Run a small end-to-end example

Activate the [CPU environment above](#match-two-point-clouds). This example also exercises training and evaluation. It generates synthetic inputs locally, including small substitutes for the real-data caches.

```sh
. .venv/bin/activate
python src/run.py smoke --device cpu --output outputs/smoke-cpu
```

Open `outputs/smoke-cpu/verification.json`. Its `flows` array records the device and two optimizer updates for each of the seven task–method combinations. Each flow generates and evaluates held-out samples. The example also runs the four torsion slicing methods, times five coupling methods on each manifold, and compares the circle solvers on three angle distributions. To exercise the real-data loaders with the paper inputs, [prepare the data](prepare/README.md), add `--data-dir data`, and choose a new output directory. [Recorded CPU and GPU runs](VERIFICATION.md#standalone-smoke-tests)

## Paper figures and tables

| Paper result | Stored measurements or settings | How to reproduce |
| --- | --- | --- |
| Figure 1 · How GeoSliM constructs a coupling | [Method schematic in the paper](https://arxiv.org/html/2612.01362v1#S3.F1) | This is a diagram of the method. |
| Figures 2 and 5 · Coupling cost and time (Appendix G.2) | [Batch-level CSV](paper_results/figures2_5_coupling_by_batch.csv) · [solver checks](paper_results/README.md#solver-validation-appendix-g2) | [Plot the measurements](#plot-the-published-results) or [repeat the timing experiment](REPRODUCTION_NOTES.md#timing-and-endpoint-batches-figures-2-and-5-appendix-g2). |
| Figures 3 and 4 · Validation curves | [Per-seed curves](paper_results/figures3_4_validation_by_seed.csv) · [plotted means](paper_results/figures3_4_validation_means.csv) | [Plot the published curves](#plot-the-published-results) or [plot new training histories](REPRODUCTION_NOTES.md#plot-new-training-histories). The [results guide](paper_results/README.md#validation-learning-curves) explains the time axis and averaging. |
| Table 1 · SidechainNet endpoint costs | [Per-seed costs](paper_results/table1_endpoint_costs.csv) | [Reconstruct a cell](paper_results/README.md#check-one-table-1-entry) or [rerun the four slicing methods](REPRODUCTION_NOTES.md#sidechainnet-endpoint-costs-table-1). |
| Table 2 · Synthetic torus flows (Appendix H.1) | [Test metrics](paper_results/table2_lrwg_test_metrics.csv) · [validation and stopping records](paper_results/README.md#lrwg-early-stopping-appendix-h1) | [Evaluate a checkpoint](#evaluate-the-published-checkpoints) or [train all three methods](REPRODUCTION_NOTES.md#train-the-flows). |
| Tables 3 and 4 · Real-data flows (Appendix G.1) | [Test metrics by seed](paper_results/tables3_4_real_data_test_metrics.csv) · [time to selected checkpoint](paper_results/tables3_4_selected_time_components.csv) | For test metrics, [prepare the data](prepare/README.md) and [evaluate a checkpoint](#evaluate-the-published-checkpoints). For elapsed time, [sum the recorded setup, training, and validation times](REPRODUCTION_NOTES.md#time-to-the-selected-flow-checkpoint-tables-3-and-4). Table 4 pairs the AG News runs by seed. |
| Table 5 · Experimental settings | [Settings in the paper](https://arxiv.org/html/2612.01362v1#A8.T5) · [flow configurations](configs/) | The table lists the settings used for the experiments. |
| Table 6 · Circle solver validation (Appendix H.8) | [Measurements for all four rows](paper_results/README.md#circle-solver-validation) | [Replay each row](REPRODUCTION_NOTES.md#circle-solver-validation-table-6). Rows 1–3 use a separate CPU environment. Row 4 uses CUDA and has a [documented cross-GPU difference](VERIFICATION.md#release-checks-on-7-december-2026). |

## Run the paper experiments

### Experiment environment

For the paper's flow and timing experiments, use Python 3.11. On Linux with an NVIDIA GPU and a CUDA 12 compatible driver, run the following from the repository root. The GPU commands check that JAX selected the GPU before proceeding.

```sh
python3.11 -m venv .venv-gpu
. .venv-gpu/bin/activate
python -m pip install 'jax[cuda12]==0.4.30' -r requirements.txt
```

To check the setup on small inputs, run `python src/run.py smoke --device gpu --output outputs/smoke-gpu`. For Table 6, follow the [row-specific installation instructions](REPRODUCTION_NOTES.md#circle-solver-validation-table-6).

### Prepare the real data

The [data preparation guide](prepare/README.md) gives the downloads, commands, filenames, and expected sample counts for SidechainNet and AG News. The synthetic torus flow generates its own data. The timing experiment uses [bundled endpoint arrays](replay_inputs/table6/exchange/manifest.json).

### Train or measure from scratch

The [experiment instructions](REPRODUCTION_NOTES.md) cover the endpoint-cost comparison, construction time at both batch sizes, and the flow runs for each dataset and coupling method. Run the commands from the repository root and give each invocation a new output directory. [Experiment entry point](src/run.py) · [Task and method configurations](configs/)

## Evaluate the published checkpoints

All 35 validation-selected checkpoints are listed by task, method, seed, and update in the [checkpoint manifest](checkpoints/manifest.csv). To evaluate a single model, activate the [GPU environment](#experiment-environment) and start with the synthetic torus task.

If you used the lightweight checkout, run `git sparse-checkout add checkpoints/lrwg/geoslim` to download the weights for this example.

```sh
python src/run.py evaluate --device gpu --task lrwg --method geoslim --seed 42 --output outputs/test-lrwg-42
```

Compare `test_w2` and `test_coord_snll` in `outputs/test-lrwg-42/results.json` with the `GeoSliM-RCFM`, seed 42 row of the [Table 2 CSV](paper_results/table2_lrwg_test_metrics.csv). The field `test_w2_n_samples` gives the number of points from each distribution used to compute test W₂. Omit `--seed` to evaluate seeds 42–46 in one invocation with a fresh output directory. Each seed then has its own subdirectory.

For a real-data task, [prepare its cache](prepare/README.md), then run one of the commands below. In a lightweight checkout, fetch the weights for the task and method you choose, for example `git sparse-checkout add checkpoints/sidechain/geoslim` or `git sparse-checkout add checkpoints/agnews/geoslim`. Use `--method sinkhorn` to evaluate hardened Sinkhorn on any task or `--method independent` for independent pairing on LRWG. Choose a new output directory for each method.

```sh
python src/run.py evaluate --task sidechain --method geoslim --data-dir data --output outputs/test-sidechain
python src/run.py evaluate --task agnews --method geoslim --data-dir data --output outputs/test-agnews
```

To evaluate your own checkpoint, add `--checkpoint path/to/checkpoint.msgpack` and specify its `--seed`. Use the same profile, task, method, and inputs as in training. The evaluator also reads `checkpoints/manifest.csv` to identify released weights, including renamed copies. If the manifest is missing from your lightweight checkout, fetch it with `git sparse-checkout add --skip-checks checkpoints/manifest.csv`.

For released weights, the program checks the task, method, seed, and paper profile against the manifest. Each evaluation writes `config.yaml` and records the weights’ SHA-256 in `results.json` as `checkpoint_sha256`. For released weights it also records the path relative to `checkpoints/` as `checkpoint_manifest_file`. [A100 checkpoint comparison by seed](verification/heldout_checkpoint_replay.csv)

## Repository layout

If you only need the published numbers, open the linked CSVs directly on GitHub. A full checkout also includes about 768 MiB of fixed replay inputs and 283 MiB of trained checkpoints.

| Location | Contents |
| --- | --- |
| [src/](src/) and [configs/](configs/) | Coupling, flow training, evaluation, plotting code, and the paper's task settings. |
| [prepare/](prepare/README.md) | Real-data preparation scripts and fixed protein chain split IDs. |
| [paper_results/](paper_results/README.md) | Measurements behind the published figures and tables, with units and aggregation rules. |
| [checkpoints/](checkpoints/manifest.csv) and [replay_inputs/](replay_inputs/) | Selected RCFM model parameters and the synthetic endpoint batches used for replay. |
| [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md) | Commands, environments, random sampling, and timing conventions for the paper experiments. |
| [VERIFICATION.md](VERIFICATION.md) and [verification/](verification/) | Which results were checked on which device, with the numerical comparisons. |

## Citation

If you use GeoSliM, please cite the paper. [Citation metadata](CITATION.cff)

```bibtex
@misc{kaetsu2026geoslim,
  title         = {Circularly Sliced Transport Couplings for Riemannian Flow Matching},
  author        = {Kaetsu, Kento and Isobe, Noboru and Imaizumi, Masaaki},
  year          = {2026},
  eprint        = {2612.01362},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.01362}
}
```

## License

The authors license their original source code, the numerical results in `paper_results/`, the trained RCFM checkpoints in `checkpoints/`, and the synthetic replay inputs in `replay_inputs/` under Creative Commons Attribution–NonCommercial 4.0 International (CC BY-NC 4.0). Third-party code, datasets, and pretrained encoder weights retain their respective terms. [License text](LICENSE) · [Attribution and third-party notices](THIRD_PARTY_NOTICES.md)
