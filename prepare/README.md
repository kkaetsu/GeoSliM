# Prepare the real data

Run the commands from the repository root. If your lightweight checkout is missing the `prepare/` directory, run `git sparse-checkout add prepare` before downloading either dataset.

For SidechainNet, activate the [CPU experiment environment](../README.md#match-two-point-clouds). AG News uses the separate encoder environment below. These inputs are used for full SidechainNet and AG News runs and for evaluating their released checkpoints. The [CPU example](../README.md#run-a-small-end-to-end-example) uses generated inputs by default.

## SidechainNet

The two SidechainNet experiments use the CASP12 release with 30% sequence-identity thinning (about 3.6 GB). The preparation script reads the [chain split identifiers](chain_splits.npz) in their recorded order and creates both datasets in one pass. [SidechainNet](https://github.com/jonathanking/sidechainnet) · [Preparation code](sidechainnet.py)

```sh
mkdir -p data
curl -fL 'https://bits.csb.pitt.edu/~jok120/sidechainnet_data/sidechainnet_casp12_30.pkl' -o data/sidechainnet_casp12_30.pkl
python prepare/sidechainnet.py data/sidechainnet_casp12_30.pkl --output data
```

| Output in `data/` | Expected contents | Used by |
| --- | --- | --- |
| `protein_general.npz` and `protein_prepro.npz` | 1,925 General and 1,783 Pre-Pro backbone angle pairs | Two-angle endpoint-cost experiment (Table 1). |
| `sidechainnet_phi_psi_window_512d.npz` | 7,302 training, 901 validation, and 923 test windows of 256 residues | SidechainNet flow training and evaluation. |

The paper profile checks all three window counts before training or evaluating a checkpoint. The smoke profile accepts smaller splits.

For the two-angle experiment, the script excludes glycine and proline as center residues. An eligible residue followed by proline belongs to the Pre-Pro group. Other eligible residues belong to the General group. The two pools have disjoint PDB accessions, and each chain contributes at most one eligible residue to its assigned group. The flow experiment uses windows of consecutive residues. [Data preparation checks](../VERIFICATION.md#endpoint-cost-table)

## AG News

The sphere task transports Business article embeddings to Sports article embeddings. Create a dedicated Python 3.11 environment for the PyTorch encoder. The example below runs on CPU. On Linux x86-64, first install the CPU wheel from the PyTorch index so that installing the encoder does not pull in a second CUDA runtime. On macOS, skip the CPU-wheel command. [PyTorch CPU wheels](https://download.pytorch.org/whl/cpu/torch/)

```sh
python3.11 -m venv .venv-encoder
. .venv-encoder/bin/activate
# Linux x86-64 only
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0'
```

```sh
python -m pip install -r requirements-agnews.txt
python prepare/materialize_ag_news_bge_sphere.py --device cpu --pair business_to_sports --output-dir data
deactivate
```

The script downloads the pinned dataset and encoder revisions, encodes each article without an instruction prefix, normalizes the embedding to unit length, and records the revisions and package versions in the cache. For training or checkpoint evaluation, activate the [JAX GPU environment](../README.md#experiment-environment) and pass `--data-dir data`. The cache is the only input the JAX run needs from the encoder. [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) · [BGE encoder](https://huggingface.co/BAAI/bge-large-en-v1.5) · [Preparation code](materialize_ag_news_bge_sphere.py)

The output is `data/ag_news_bge_large_en_v1_5_business_to_sports.npz`. For each class, it contains 27,000 training, 3,000 validation, and 1,900 test embeddings of dimension 1,024. If you already have the paper's cache, place it at that path before running `flow` or `evaluate`. The original cache identified the dataset and encoder by name. Small floating-point differences can occur when re-encoding on another system. [Comparison with the original embeddings](../VERIFICATION.md#release-checks-on-7-december-2026)

For a small encoder check, add `--max-train-per-class 4 --max-val-per-class 4 --max-test-per-class 4` and use a separate output directory. The example preserves the original split order and writes four examples per class per split. The paper profile checks all three split sizes before training or checkpoint evaluation.

[Run the experiments](../REPRODUCTION_NOTES.md) · [Evaluate a released checkpoint](../README.md#evaluate-the-published-checkpoints) · [Data and model credits](../THIRD_PARTY_NOTICES.md)
