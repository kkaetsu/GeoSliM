"""Plot archived measurements or the outputs of paper-profile timing and training runs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from figure_inputs import mean_learning_curves, read_timing_runs, read_training_runs

ROOT = Path(__file__).resolve().parents[1]
COUPLINGS = {"Independent": ("#737373", "s"), "Hardened Sinkhorn": ("#d17c05", "^"),
             "GeoSliM": ("#0072b2", "o"), "POT": ("#222222", "D")}
FLOWS = {"GeoSliM-RCFM": "#0072b2", "Hardened Sinkhorn RCFM": "#d17c05"}


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def coupling_figures(rows, output, *, sizes=(8192, 16384)):
    fig2, axes2 = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
    extended = 16384 in sizes
    if extended:
        fig5, axes5 = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    titles = {"sphere": "Sphere: vMF to vMF", "torus": "Torus: LRWG to LRWG"}
    for col, manifold in enumerate(("sphere", "torus")):
        axes2[col].set(title=titles[manifold], xscale="log", xlabel="Construction time (s)")
        if extended:
            axes5[0, col].set_title(titles[manifold])
        for method, (color, marker) in COUPLINGS.items():
            sample = rows[(rows.manifold == manifold) & (rows.method == method)]
            groups = sample.groupby("batch_size")
            if groups.size().to_dict() != dict.fromkeys(sizes, 6):
                raise ValueError(f"Incomplete data for {manifold}, {method}")
            metrics = ["construction_seconds", "excess_cost_percent"]
            means, sd = groups[metrics].mean(), groups[metrics].std(ddof=1)
            label = {"POT": "Exact assignment", "GeoSliM": "GeoSliM (L = 256)"}.get(method, method)
            style = dict(color=color, marker=marker, capsize=2, label=label)
            timing, cost = metrics
            axes2[col].errorbar(means.loc[8192, timing], means.loc[8192, cost],
                                xerr=sd.loc[8192, timing], yerr=sd.loc[8192, cost], **style)
            if extended:
                for ax, field in zip(axes5[:, col], (cost, timing)):
                    ax.errorbar(means.index, means[field], yerr=sd[field], **style)
                    ax.set_xticks(means.index)
        if extended:
            axes5[1, col].set(yscale="log", xlabel="Batch size")
    axes2[0].set_ylabel(r"Empirical-OT excess $R_B$ (%)")
    figures = [(fig2, axes2[0], "Fig2")]
    if extended:
        figures.append((fig5, axes5[0, 0], "Fig5"))
        axes5[0, 0].set_ylabel(r"Empirical-OT excess $R_B$ (%)")
        axes5[1, 0].set_ylabel("Construction time (s)")
    for fig, ax, name in figures:
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
        save(fig, output, name)


def learning_figures(observations, means, output, *, datasets=("SidechainNet", "AG News/BGE")):
    titles = {"SidechainNet": "SidechainNet: uniform to protein torsion windows",
              "AG News/BGE": "AG News/BGE: Business to Sports"}
    for panel, dataset in (("3a", "SidechainNet"), ("3b", "AG News/BGE"), ("4", "AG News/BGE")):
        if dataset not in datasets:
            continue
        fig, ax = plt.subplots(figsize=(5.4, 3.7), layout="constrained")
        xfield = "step" if panel == "4" else "cumulative_training_hours"
        scale = 1000 if panel == "4" else 1
        for method, color in FLOWS.items():
            raw = observations[(observations.dataset == dataset) & (observations.method == method)]
            curve = means[(means.figure == panel) & (means.method == method)].sort_values(xfield)
            if raw.seed.nunique() != 5 or curve.empty:
                raise ValueError(f"Incomplete curves for figure {panel}, {method}")
            for _, run in raw.groupby("seed"):
                run = run.sort_values(xfield)
                ax.plot(run[xfield] / scale, run.validation_w2, color=color, alpha=.27, lw=.8)
            x, y = curve[xfield].to_numpy() / scale, curve.mean_validation_w2.to_numpy()
            if panel == "3a":
                sd = curve.band_sample_sd.to_numpy()
                ax.fill_between(x, y - sd, y + sd, color=color, alpha=.13)
            label = f"{method} (L = 512)" if method == "GeoSliM-RCFM" else method
            ax.plot(x, y, label=label, color=color, lw=2)
        ax.set(title=titles[dataset], ylabel=r"Validation $W_2$", xlabel="Training updates (thousands)" if panel == "4"
               else "Cumulative training-loop time (h)")
        ax.legend()
        save(fig, output, f"Fig{panel}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--results-dir", type=Path, default=ROOT / "paper_results",
                        help="Archive containing the three published figure CSVs (default: paper_results)")
    inputs.add_argument("--timing-results", type=Path, nargs="+", metavar="CSV",
                        help="One or both results.csv files from the 8192 and 16384 timing runs")
    inputs.add_argument("--flow-runs", type=Path, nargs="+", metavar="DIR",
                        help="Training output directories for both methods of a real-data task")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory for these figures")
    args = parser.parse_args()
    out = args.output_dir
    if args.timing_results:
        rows = read_timing_runs(args.timing_results)
        out.mkdir(parents=True, exist_ok=False)
        rows.to_csv(out / "timing_plot_data.csv", index=False)
        coupling_figures(rows, out, sizes=sorted(rows.batch_size.unique()))
    elif args.flow_runs:
        observations = read_training_runs(args.flow_runs)
        means = mean_learning_curves(observations)
        out.mkdir(parents=True, exist_ok=False)
        observations.to_csv(out / "validation_by_seed.csv", index=False)
        means.to_csv(out / "validation_means.csv", index=False)
        learning_figures(observations, means, out, datasets=set(observations.dataset))
    else:
        rows = pd.read_csv(args.results_dir / "figures2_5_coupling_by_batch.csv")
        observations = pd.read_csv(args.results_dir / "figures3_4_validation_by_seed.csv")
        means = pd.read_csv(args.results_dir / "figures3_4_validation_means.csv")
        out.mkdir(parents=True, exist_ok=False)
        coupling_figures(rows, out)
        learning_figures(observations, means, out)


if __name__ == "__main__":
    main()
