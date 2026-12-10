"""Read paper-profile timing and training outputs for the quantitative figures."""
import json
import warnings

import numpy as np
import pandas as pd


TIMING_METHODS = {"independent": "Independent", "sinkhorn": "Hardened Sinkhorn",
                  "geoslim": "GeoSliM", "pot": "POT", "scipy": "SciPy"}
FLOW_METHODS = {"geoslim": "GeoSliM-RCFM", "sinkhorn": "Hardened Sinkhorn RCFM"}
DATASETS = {"sidechain": "SidechainNet", "agnews": "AG News/BGE"}


def warn_if_hardware_differs(hardware, records, times):
    if (hardware.nunique() > 1).any():
        pairs = hardware.fillna("unknown").drop_duplicates().itertuples(index=False, name=None)
        labels = ", ".join(f"{backend}/{device}" for backend, device in pairs)
        warnings.warn(f"{records} use different backends or device models ({labels}). "
                      f"{times.capitalize()} may not be comparable.", stacklevel=3)
    elif hardware.isna().any().any():
        warnings.warn(f"{records} lack complete backend or device information. "
                      f"Check the measurement hardware before comparing {times}.", stacklevel=3)


def read_timing_runs(paths):
    """Convert run.py timing result columns to the units and names used by the plots."""
    rows = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    if not ((rows["slices"] == 256) & (rows["dimension"] == 1024)).all():
        raise ValueError("Timing figures require the paper setting (256 slices, dimension 1024).")
    rows = rows.rename(columns={"n": "batch_size", "seed": "endpoint_seed",
                                "seconds": "construction_seconds", "excess_percent": "excess_cost_percent"})
    rows["method"] = rows["method"].map(TIMING_METHODS.__getitem__)
    sizes = set(rows["batch_size"])
    if sizes not in ({8192}, {8192, 16384}):
        raise ValueError("Supply the 8192 timing run for Figure 2, and add the 16384 run for Figure 5.")
    rows = rows.loc[rows.method != "SciPy"].copy()
    keys = ["manifold", "batch_size", "method", "endpoint_seed"]
    expected = pd.MultiIndex.from_product([["sphere", "torus"], sorted(sizes),
                                            ["Independent", "Hardened Sinkhorn", "GeoSliM", "POT"],
                                            range(7300, 7306)], names=keys)
    actual = pd.MultiIndex.from_frame(rows[keys])
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected one timing per manifold, size, plotted method and seed 7300–7305.")
    metrics = ["construction_seconds", "excess_cost_percent"]
    if not np.isfinite(rows[metrics]).all().all() or (rows.construction_seconds <= 0).any():
        raise ValueError("Expected finite timing measurements with positive construction times.")
    hardware = rows.reindex(columns=["backend", "device"])
    warn_if_hardware_differs(hardware, "Timing records", "construction times")
    return pd.concat([rows[keys + metrics], hardware], axis=1).sort_values(keys)


def read_training_runs(paths):
    """Collect the five completed runs per method of each supplied real-data task."""
    import yaml  # Needed only to read the training configurations.

    curves = []
    seen = set()
    for directory in paths:
        summaries = sorted(directory.glob("seed-*/results.json"))
        if (directory / "results.json").is_file():
            summaries.append(directory / "results.json")
        if not summaries:
            raise ValueError(f"No completed training runs found in {directory}")
        for summary in summaries:
            run = json.loads(summary.read_text())
            task, method, seed = run["task"], run["method"], run["seed"]
            if (run["profile"] != "paper" or "training_seconds" not in run
                    or task not in DATASETS or method not in FLOW_METHODS):
                raise ValueError(f"Expected a completed paper-profile real-data training run: {summary}")
            if method == "geoslim":
                config_path = summary.parent / "config.yaml"
                with config_path.open() as config_file:
                    slices = yaml.safe_load(config_file)["strategy"]["iter_budget"]
                if slices != 512:
                    raise ValueError(f"Expected L = 512 in {config_path}, found {slices}")
            if (task, method, seed) in seen:
                raise ValueError(f"Duplicate training run: {task}, {method}, seed {seed}")
            seen.add((task, method, seed))
            files = list(summary.parent.glob("evaluation_history_*.csv"))
            if len(files) != 1:
                raise ValueError(f"Expected one evaluation history beside {summary}")
            history = pd.read_csv(files[0], usecols=["data_pass", "train_time", "step", "w2"]).sort_values("data_pass")
            if not np.array_equal(history.data_pass, np.arange(1, len(history) + 1)):
                raise ValueError(f"Missing or duplicate data passes: {files[0]}")
            if not np.isfinite(history.train_time).all() or (history.train_time < 0).any():
                raise ValueError(f"Invalid training time: {files[0]}")
            history["cumulative_training_hours"] = history.train_time.cumsum() / 3600
            if not history.step.isna().equals(history.w2.isna()):
                raise ValueError(f"Incomplete validation measurement: {files[0]}")
            curve = history.loc[history.step.notna(), ["step", "cumulative_training_hours", "w2"]].copy()
            if curve.empty or curve.step.iloc[-1] != run["final_step"]:
                raise ValueError(f"History does not reach the recorded final step: {files[0]}")
            if task == "sidechain":
                # Figure 3a includes the zero-velocity validation baseline at time zero.
                curve = pd.concat([pd.DataFrame([{"step": 0, "cumulative_training_hours": 0.,
                                                  "w2": run["baseline_w2"]["val"]}]), curve])
            if (not np.isfinite(curve).all().all() or not (np.diff(curve.step) > 0).all()
                    or not (np.diff(curve.cumulative_training_hours) > 0).all()):
                raise ValueError(f"Expected finite observations in increasing step and time order: {files[0]}")
            curves.append(curve.rename(columns={"w2": "validation_w2"}).assign(
                dataset=DATASETS[task], method=FLOW_METHODS[method], seed=seed,
                backend=run.get("backend") or None, device=run.get("device") or None))
    for task in {task for task, _, _ in seen}:
        for method in FLOW_METHODS:
            if {seed for t, m, seed in seen if (t, m) == (task, method)} != set(range(42, 47)):
                raise ValueError(f"{task}/{method} requires exactly seeds 42–46 for the paper figures.")
    observations = pd.concat(curves, ignore_index=True)
    for dataset, group in observations.groupby("dataset"):
        hardware = group[["backend", "device"]].drop_duplicates()
        warn_if_hardware_differs(hardware, f"Figure 3 training runs for {dataset}", "training times")
    return observations


def mean_learning_curves(observations):
    """Interpolate on shared time ranges and average AG News at shared logged updates."""
    parts = []
    for (dataset, method), group in observations.groupby(["dataset", "method"]):
        runs = [run.sort_values("step") for _, run in group.groupby("seed")]
        sidechain = dataset == DATASETS["sidechain"]
        start = max(run.cumulative_training_hours.iloc[0] for run in runs)
        end = min(run.cumulative_training_hours.iloc[-1] for run in runs)
        if start >= end:
            raise ValueError(f"No shared training-time interval for {dataset}, {method}.")
        grid = np.linspace(start, end, 180 if sidechain else 160)
        values = np.stack([np.interp(grid, run.cumulative_training_hours, run.validation_w2) for run in runs])
        parts.append(pd.DataFrame({
            "figure": "3a" if sidechain else "3b", "dataset": dataset, "method": method,
            "cumulative_training_hours": grid, "mean_validation_w2": values.mean(axis=0),
            "band_sample_sd": values.std(axis=0, ddof=1) if sidechain else np.nan,
        }))
        if not sidechain:
            shared = group.pivot(index="step", columns="seed", values="validation_w2").dropna()
            if shared.empty:
                raise ValueError(f"No common logged updates for {dataset}, {method}.")
            parts.append(shared.mean(axis=1).rename("mean_validation_w2").reset_index().assign(
                figure="4", dataset=dataset, method=method))
    return pd.concat(parts, ignore_index=True)
