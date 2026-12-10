"""Train and evaluate the sphere and flat-torus RCFM models."""
from pathlib import Path
import csv
import hashlib
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes, to_bytes
from omegaconf import OmegaConf

from core.manifolds.sphere_eigenvalues_sd import compute_sphere_eigenvalues_sd
from core.manifolds.torus_fourier import compute_torus_eigenvalues
from core.spectral_weights import compute_spectral_weights
from datasets.sphere_embedding_datasets import load_cached_sphere_embedding_dataset
from datasets.torus_datasets import load_low_rank_wrapped_gaussian_mixture_dataset
from datasets.torus_window_datasets import load_cached_torus_window_dataset
from models.fmogg_model import FMOGGModel
from strategies.dispatch import get_matching_fn
from training import trainer
from utils.metrics_logger import MetricsLogger

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
LOADERS = {"lrwg": load_low_rank_wrapped_gaussian_mixture_dataset,
           "sidechain": load_cached_torus_window_dataset, "agnews": load_cached_sphere_embedding_dataset}


def read_checkpoint(path, task, method, seed, profile):
    """Identify the exact bytes being evaluated, including renamed copies of released models."""
    weights = path.read_bytes()
    digest = hashlib.sha256(weights).hexdigest()
    identity = {"checkpoint": path.name, "checkpoint_sha256": digest}
    directory = Path(__file__).resolve().parents[1] / "checkpoints"
    with (directory / "manifest.csv").open(newline="") as file:
        entries = list(csv.DictReader(file))
    resolved = path.resolve()
    for row in entries:
        if (directory / row["file"]).resolve() == resolved and row["sha256"] != digest:
            raise ValueError(f"Checkpoint {path} does not match its SHA-256 in the release manifest")
    matches = [row for row in entries if row["sha256"] == digest]
    for row in matches:
        if profile == "paper" and (row["task"], row["method"], int(row["seed"])) == (task, method, seed):
            identity["checkpoint_manifest_file"] = row["file"]
            return weights, identity
    if matches:
        files = ", ".join(row["file"] for row in matches)
        raise ValueError(f"Released checkpoint {files} does not match the requested "
                         f"{profile} profile, task {task}, method {method}, seed {seed}")
    return weights, identity


def run_flow(task, method, seed, profile, data_dir, out, checkpoint=None):
    """With a checkpoint, run the same held-out evaluation without training."""
    if checkpoint is not None:
        weights_bytes, checkpoint_identity = read_checkpoint(checkpoint, task, method, seed, profile)
    cfg = OmegaConf.load(CONFIGS / f"{task}.yaml")
    cfg.experiment.seed = seed
    manifold = cfg.dataset.manifold_type
    if method == "independent":
        cfg.strategy = OmegaConf.load(CONFIGS / "strategies/rfm.yaml")
    elif method == "sinkhorn":
        suffix = "torus" if manifold == "torus" else "sphere_sd"
        cfg.strategy = OmegaConf.load(CONFIGS / f"strategies/ot_geodesic_{suffix}.yaml")
    if task != "lrwg":
        cfg.dataset.cache_path = str(data_dir / cfg.dataset.cache_filename)
    if profile == "smoke":
        cfg.training.update(dict(n_steps=2, batch_size=8, eval_dense_until=2,
                                 eval_interval_dense=1, eval_interval_sparse=1,
                                 use_bfloat16=False, gradient_checkpointing=False))
        cfg.model.update(dict(d_model=16, num_layers=2))
        cfg.evaluation.update(dict(num_steps=8, w2_max_samples=8, val_batch_size=4))
        cfg.strategy.n_eigenfunctions = 6
        if method == "geoslim":
            cfg.strategy.iter_budget = 4
        if task == "lrwg":
            cfg.dataset.update(dict(dim=8, n_samples=80))
        else:
            # Preserve the input feature dimension even for small genuine caches.
            cfg.dataset.expected_split_sizes = {}
            with np.load(cfg.dataset.cache_path, allow_pickle=False) as cache:
                cfg.dataset.dim = cache["target"].shape[1]
                if task == "sidechain":
                    cfg.dataset.window_length = cfg.dataset.dim // 2
    out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, out / "config.yaml")
    setup_start = time.perf_counter()
    data = LOADERS[task](cfg)
    if profile == "smoke":
        for key in ("source", "target", "val_source", "val_target", "test_source", "test_target"):
            limit = 16 if key in ("source", "target") else 8
            data[key] = data[key][:limit]
    dim, k = int(cfg.dataset.dim), int(cfg.strategy.n_eigenfunctions)
    geometry = dict(manifold_type=manifold, dim=dim)
    if checkpoint is None:
        eigenvalues = (compute_torus_eigenvalues if manifold == "torus" else
                       compute_sphere_eigenvalues_sd)(dim, k)
        geometry.update(n_eigenvectors=k, eigenvalues=eigenvalues, eigenvectors=jnp.zeros((1, k)),
                        tau=jnp.asarray(float(cfg.strategy.tau)))
        weights = compute_spectral_weights(eigenvalues, cfg.strategy.metric_type, cfg.strategy.tau)
    for name in ("source_distribution", "source_n_mixtures", "source_kappa", "source_centers",
                 "source_rank", "source_noise_scale", "source_factor_scale", "source_factor_loadings"):
        if data.get(name) is not None:
            geometry[name] = data[name]
    model = FMOGGModel(d_model=cfg.model.d_model, num_layers=cfg.model.num_layers,
                       manifold_type=manifold, dtype=jnp.bfloat16 if cfg.training.use_bfloat16 else None,
                       use_remat=cfg.training.gradient_checkpointing, fourier=cfg.model.fourier)
    key, init_key = jax.random.split(jax.random.PRNGKey(seed))
    params = model.init(init_key, t=0.5, x=data["source"][:1])
    jax.block_until_ready(model.apply(params, t=jnp.array([0.5, 0.5]), x=data["source"][:2]))
    setup_s = time.perf_counter() - setup_start
    settings = dict(div_mode=cfg.evaluation.div_mode_final, num_steps=cfg.evaluation.num_steps,
                    compute_nll_metric=cfg.evaluation.compute_nll_final, compute_w2_metric=True,
                    w2_max_samples=cfg.evaluation.w2_max_samples,
                    eval_batch_size=cfg.evaluation.get("val_batch_size"))
    test_source, test_target = data["test_source"], data["test_target"]
    _, test_key = jax.random.split(key)
    def evaluate(selected):
        return evaluate_checkpoint(model, selected, geometry, manifold, test_source, test_target,
                                   test_key, settings, profile, out)

    if checkpoint is not None:
        selected = from_bytes(params, weights_bytes)
        leaves = jax.tree_util.tree_leaves(selected)
        if any(a.shape != b.shape for a, b in zip(leaves, jax.tree_util.tree_leaves(params))):
            raise ValueError(f"Checkpoint architecture differs from the {profile} configuration")
        if not all(np.isfinite(np.asarray(leaf)).all() for leaf in leaves):
            raise ValueError("Checkpoint contains non-finite parameters")
        summary = dict(task=task, method=method, seed=seed, profile=profile, **checkpoint_identity,
                       backend=jax.default_backend(), device=jax.devices()[0].device_kind, **evaluate(selected))
        (out / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        return summary

    baselines = {}
    if cfg.evaluation.compute_initial_baselines:
        def zero_velocity(params, t, x):
            return jnp.zeros_like(x)
        for split, salt in (("val", 10001), ("test", 10002)):
            baseline = trainer.evaluate_metrics_manifold(
                zero_velocity, None, geometry, data[f"{split}_source"], data[f"{split}_target"],
                manifold, key=jax.random.fold_in(jax.random.PRNGKey(seed), salt), **settings)
            baselines[split] = float(baseline["w2_distance"])
    start = time.perf_counter()
    params, _, metrics = trainer.train_loop(cfg, model, params, geometry, weights,
                                            get_matching_fn(cfg.strategy.name), data, key, compile_time=setup_s)
    elapsed = time.perf_counter() - start
    if not (metrics["completed_planned_iterations"] or metrics.get("early_stopped")):
        raise RuntimeError("Training ended before the configured stopping condition")
    history = np.asarray(metrics["loss_history"])
    if not history.size or not np.isfinite(history).all():
        raise FloatingPointError("Missing or non-finite training loss")
    MetricsLogger(out).save_evaluation_history(metrics, cfg.strategy.name)
    selected = metrics.get("best_eval_params", metrics.get("ema_params", params))
    (out / "checkpoint.msgpack").write_bytes(to_bytes(selected))
    selected_step = metrics["best_eval_step"]
    selected_pass = next(e["data_pass"] for e in metrics["evaluation"] if e["step"] == selected_step)
    times = metrics["time_records"]
    train_s = sum(times["train_times"][:selected_pass])
    val_s = sum(seconds for step, seconds in times["eval_times"].items() if step <= selected_step)
    total_s = setup_s + train_s + val_s
    values = evaluate(selected)
    summary = dict(task=task, method=method, seed=seed, profile=profile, dimension=dim,
                   device=jax.devices()[0].device_kind, backend=jax.default_backend(),
                   updates=int(metrics["evaluation"][-1]["step"]), selected_step=metrics.get("best_eval_step"),
                   loss=float(history[-1]), training_seconds=elapsed, baseline_w2=baselines,
                   early_stopped=bool(metrics.get("early_stopped", False)),
                   final_step=int(metrics["evaluation"][-1]["step"]), setup_s=setup_s,
                   training_to_selected_s=train_s, validation_to_selected_s=val_s,
                   logged_hours_to_selected_checkpoint=total_s / 3600., **values)
    (out / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def evaluate_checkpoint(model, selected, geometry, manifold, test_source, test_target,
                        test_key, settings, profile, out):
    field = trainer._make_velocity_field_manifold(model)
    final = trainer.evaluate_metrics_manifold(field, selected, geometry, test_source, test_target,
                                              manifold, key=test_key, **settings)
    limit = settings["w2_max_samples"]
    values = {"test_w2": float(final["w2_distance"]),
              "test_w2_n_samples": len(test_target) if limit is None else min(len(test_target), limit)}
    if settings["compute_nll_metric"]:
        if final.get("nll_failed") or final.get("nll_skipped"):
            raise RuntimeError(f"Final score unavailable: {final.get('nll_error')}")
        values["test_coord_snll"] = float(final["nll_mean"])
    if not all(np.isfinite(value) for value in values.values()):
        raise FloatingPointError(values)
    if profile == "smoke":
        # Exercise the saved model's ODE, including the manifold projection.
        generated = trainer._generate_samples_ode_manifold(field, selected, test_source, manifold,
                                                           settings["num_steps"])
        points = np.asarray(generated)
        valid = (np.allclose(np.linalg.norm(points, axis=1), 1, atol=1e-5) if manifold == "sphere"
                 else np.all((points >= 0) & (points < 2*np.pi)))
        if not valid or not np.isfinite(points).all() or points.shape != test_source.shape:
            raise ValueError("Invalid generated sample")
        np.savez_compressed(out / "samples.npz", source=np.asarray(test_source), generated=points,
                            target=np.asarray(test_target))
    return values
