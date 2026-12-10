"""Benchmark equal-weight 1D circular OT solvers.

This script separates true W2 coupling solvers from cost-only baselines.

Examples:
    JAX_PLATFORMS=cpu python src/benchmark_circle_ot_solvers.py \
        --device cpu --sizes 64,128 --directions 1,16 --repeat 5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.circular_ot import (  # noqa: E402
    DEFAULT_COARSE_SHIFTS,
    DEFAULT_REFINE_RADIUS,
    DEFAULT_SUBSAMPLE_STRIDE,
    DEFAULT_TOP_K,
    circular_1d_ot_binary_refine,
    circular_1d_ot_binary_search,
    circular_1d_ot_coarse_refine,
    circular_1d_ot_cyclic_chunked,
    circular_1d_ot_cyclic_exact,
    circular_distance,
    circular_w1_level_median_cost,
    linear_circular_ot_uniform_cost,
)

W2_SOLVERS = (
    "binary",
    "binary_refine",
    "coarse_refine",
    "cyclic_vmap",
    "cyclic_chunked",
)
COST_ONLY_SOLVERS = ("w1_level_median", "lcot_uniform", "pot_circle")
ALL_SOLVERS = W2_SOLVERS + COST_ONLY_SOLVERS


@dataclass(frozen=True)
class PotStatus:
    available: bool
    reason: str


def _parse_csv_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def _parse_csv_strings(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _block_until_ready_tree(tree: Any) -> None:
    if isinstance(tree, tuple):
        for item in tree:
            _block_until_ready_tree(item)
        return
    if hasattr(tree, "block_until_ready"):
        tree.block_until_ready()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def _pot_status() -> PotStatus:
    try:
        from ot.lp import wasserstein_circle  # noqa: F401

        return PotStatus(True, "available")
    except Exception as exc:
        return PotStatus(False, f"{type(exc).__name__}: {exc}")


def _generate_angles(
    key: jax.Array,
    *,
    directions: int,
    size: int,
    distribution: str,
    dtype: jnp.dtype,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    key_source, key_target, key_noise = jax.random.split(key, 3)
    two_pi = jnp.array(2 * math.pi, dtype=dtype)

    if distribution == "random":
        source = jax.random.uniform(key_source, (directions, size), dtype=dtype) * two_pi
        target = jax.random.uniform(key_target, (directions, size), dtype=dtype) * two_pi
        return source, target

    if distribution == "shifted":
        source = jax.random.uniform(key_source, (directions, size), dtype=dtype) * two_pi
        noise = jax.random.normal(key_noise, (directions, size), dtype=dtype) * 0.02
        target = jnp.mod(source + jnp.array(0.35, dtype=dtype) + noise, two_pi)
        return source, target

    if distribution == "clustered":
        centers = jax.random.uniform(key_source, (directions, 1), dtype=dtype) * two_pi
        source = jnp.mod(centers + 0.25 * jax.random.normal(key_target, (directions, size), dtype=dtype), two_pi)
        target = jnp.mod(centers + 0.45 + 0.35 * jax.random.normal(key_noise, (directions, size), dtype=dtype), two_pi)
        return source, target

    raise ValueError(f"unknown distribution: {distribution}")


def _matching_cost_batch(
    source: jnp.ndarray,
    target: jnp.ndarray,
    matching: jnp.ndarray,
) -> jnp.ndarray:
    def one(src, tgt, mtc):
        return jnp.mean(jnp.square(circular_distance(src, tgt[mtc])))

    return jax.vmap(one)(source, target, matching)


def _solver_callable(
    name: str,
    *,
    chunk_size: int,
    refine_radius: int,
    coarse_shifts: int,
    top_k: int,
    subsample_stride: int,
):
    if name == "binary":
        return lambda source, target: jax.vmap(circular_1d_ot_binary_search)(source, target)
    if name == "binary_refine":
        return lambda source, target: jax.vmap(
            lambda src, tgt: circular_1d_ot_binary_refine(
                src, tgt, refine_radius=refine_radius
            )
        )(source, target)
    if name == "coarse_refine":
        return lambda source, target: jax.vmap(
            lambda src, tgt: circular_1d_ot_coarse_refine(
                src,
                tgt,
                coarse_shifts=coarse_shifts,
                top_k=top_k,
                refine_radius=refine_radius,
                subsample_stride=subsample_stride,
            )
        )(source, target)
    if name == "cyclic_vmap":
        return lambda source, target: jax.vmap(circular_1d_ot_cyclic_exact)(source, target)
    if name == "cyclic_chunked":
        return lambda source, target: jax.vmap(
            lambda src, tgt: circular_1d_ot_cyclic_chunked(
                src, tgt, chunk_size=chunk_size
            )
        )(source, target)
    if name == "w1_level_median":
        return lambda source, target: jax.vmap(circular_w1_level_median_cost)(source, target)
    if name == "lcot_uniform":
        return lambda source, target: jax.vmap(linear_circular_ot_uniform_cost)(source, target)
    raise ValueError(f"unknown JAX solver: {name}")


def _run_jax_solver(
    name: str,
    source: jnp.ndarray,
    target: jnp.ndarray,
    *,
    repeat: int,
    warmup: int,
    chunk_size: int,
    refine_radius: int,
    coarse_shifts: int,
    top_k: int,
    subsample_stride: int,
) -> tuple[float, float, float, Any]:
    solver = jax.jit(
        _solver_callable(
            name,
            chunk_size=chunk_size,
            refine_radius=refine_radius,
            coarse_shifts=coarse_shifts,
            top_k=top_k,
            subsample_stride=subsample_stride,
        )
    )

    start = time.perf_counter()
    result = solver(source, target)
    _block_until_ready_tree(result)
    compile_ms = (time.perf_counter() - start) * 1000.0

    for _ in range(warmup):
        warm = solver(source, target)
        _block_until_ready_tree(warm)

    times = []
    last_result = None
    for _ in range(repeat):
        start = time.perf_counter()
        last_result = solver(source, target)
        _block_until_ready_tree(last_result)
        times.append((time.perf_counter() - start) * 1000.0)

    return (
        compile_ms,
        float(statistics.mean(times)),
        float(statistics.pstdev(times)) if len(times) > 1 else 0.0,
        last_result,
    )


def _run_pot_solver(
    source: jnp.ndarray,
    target: jnp.ndarray,
    *,
    repeat: int,
    warmup: int,
) -> tuple[float, float, float, np.ndarray]:
    from ot.lp import wasserstein_circle

    source_np = np.asarray(source) / (2 * np.pi)
    target_np = np.asarray(target) / (2 * np.pi)

    def compute() -> np.ndarray:
        values = []
        for src, tgt in zip(source_np, target_np, strict=True):
            raw_cost = np.asarray(wasserstein_circle(src, tgt, p=2)).reshape(-1)[0]
            values.append(float(raw_cost) * (2 * np.pi) ** 2)
        return np.asarray(values, dtype=np.float64)

    for _ in range(warmup):
        compute()

    times = []
    last = None
    for _ in range(repeat):
        start = time.perf_counter()
        last = compute()
        times.append((time.perf_counter() - start) * 1000.0)

    return (
        0.0,
        float(statistics.mean(times)),
        float(statistics.pstdev(times)) if len(times) > 1 else 0.0,
        last if last is not None else compute(),
    )


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks


def _correlations(values: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    if values.size < 2 or np.std(values) == 0 or np.std(reference) == 0:
        return float("nan"), float("nan")
    pearson = float(np.corrcoef(values, reference)[0, 1])
    spearman = float(np.corrcoef(_rankdata(values), _rankdata(reference))[0, 1])
    return pearson, spearman


def _numeric_mean(rows: list[dict[str, Any]], key: str) -> float:
    values = []
    for row in rows:
        value = row.get(key, "")
        if value in ("", "N/A", None):
            continue
        value = float(value)
        if not np.isnan(value):
            values.append(value)
    return float(np.mean(values)) if values else float("nan")


def _write_summary(rows: list[dict[str, Any]], output_path: Path) -> None:
    group_keys = ("solver", "size", "directions", "distribution", "dtype", "device")
    numeric_keys = (
        "compile_ms",
        "runtime_ms_mean",
        "runtime_ms_std",
        "throughput_slices_per_sec",
        "cost_abs_error_mean",
        "cost_rel_error_mean",
        "matching_disagreement_mean",
        "matching_cost_abs_error_mean",
        "pearson_exact_w2",
        "spearman_exact_w2",
    )
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(row)

    fieldnames = list(group_keys) + [f"{key}_mean" for key in numeric_keys] + ["n_rows"]
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key_values, group_rows in sorted(groups.items()):
            out = dict(zip(group_keys, key_values, strict=True))
            for key in numeric_keys:
                out[f"{key}_mean"] = _numeric_mean(group_rows, key)
            out["n_rows"] = len(group_rows)
            writer.writerow(out)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="auto")
    parser.add_argument("--sizes", type=_parse_csv_ints, default=[64, 128, 256, 512, 1024])
    parser.add_argument("--directions", type=_parse_csv_ints, default=[1, 16, 64])
    parser.add_argument("--solvers", type=_parse_csv_strings, default=list(ALL_SOLVERS))
    parser.add_argument("--seeds", type=_parse_csv_ints, default=[0, 1, 2])
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--coarse-shifts", type=int, default=DEFAULT_COARSE_SHIFTS)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--refine-radius", type=int, default=DEFAULT_REFINE_RADIUS)
    parser.add_argument("--subsample-stride", type=int, default=DEFAULT_SUBSAMPLE_STRIDE)
    parser.add_argument(
        "--reference-solver",
        choices=("cyclic_vmap", "cyclic_chunked", "none"),
        default="cyclic_vmap",
        help=(
            "Exact solver used for accuracy metrics. Use 'none' for very large "
            "speed-only runs where exact O(N^2) reference is too expensive."
        ),
    )
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument(
        "--distribution",
        choices=("random", "shifted", "clustered"),
        default="random",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/circle_ot_benchmark"),
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    unknown = sorted(set(args.solvers) - set(ALL_SOLVERS))
    if unknown:
        raise ValueError(f"unknown solvers: {unknown}; available={ALL_SOLVERS}")

    if args.device != "auto":
        jax.config.update("jax_platforms", "cuda" if args.device == "gpu" else "cpu")
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    backend = jax.default_backend()
    if args.device != "auto" and backend != args.device:
        raise RuntimeError(f"Requested {args.device}, but JAX initialized {backend}")
    dtype = np.dtype(args.dtype)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    pot_status = _pot_status()
    devices = jax.devices()
    device_label = ",".join(f"{device.platform}:{device.device_kind}" for device in devices)

    rows: list[dict[str, Any]] = []
    result_path = args.output_dir / "results.csv"
    summary_path = args.output_dir / "summary.csv"
    metadata_path = args.output_dir / "metadata.json"

    for size in args.sizes:
        for directions in args.directions:
            for seed in args.seeds:
                key = jax.random.PRNGKey(seed)
                source, target = _generate_angles(
                    key,
                    directions=directions,
                    size=size,
                    distribution=args.distribution,
                    dtype=dtype,
                )
                if source.dtype != dtype or target.dtype != dtype:
                    raise RuntimeError(f"Requested {dtype} inputs, got {source.dtype} and {target.dtype}")
                source.block_until_ready()
                target.block_until_ready()

                if args.reference_solver == "none":
                    reference_costs_np = None
                    reference_matchings_np = None
                else:
                    _, _, _, reference_result = _run_jax_solver(
                        args.reference_solver,
                        source,
                        target,
                        repeat=1,
                        warmup=0,
                        chunk_size=args.chunk_size,
                        refine_radius=args.refine_radius,
                        coarse_shifts=args.coarse_shifts,
                        top_k=args.top_k,
                        subsample_stride=args.subsample_stride,
                    )
                    reference_costs, reference_matchings = reference_result
                    reference_costs_np = np.asarray(reference_costs)
                    reference_matchings_np = np.asarray(reference_matchings)

                for solver_name in args.solvers:
                    row: dict[str, Any] = {
                        "solver": solver_name,
                        "size": size,
                        "directions": directions,
                        "seed": seed,
                        "distribution": args.distribution,
                        "dtype": source.dtype.name,
                        "device": device_label,
                        "chunk_size": args.chunk_size,
                        "coarse_shifts": args.coarse_shifts,
                        "top_k": args.top_k,
                        "refine_radius": args.refine_radius,
                        "subsample_stride": args.subsample_stride,
                    }

                    if solver_name == "pot_circle":
                        if not pot_status.available:
                            row.update(
                                {
                                    "status": "skipped",
                                    "skip_reason": pot_status.reason,
                                }
                            )
                            rows.append(row)
                            continue
                        compile_ms, runtime_mean, runtime_std, costs = _run_pot_solver(
                            source,
                            target,
                            repeat=args.repeat,
                            warmup=args.warmup,
                        )
                        costs_np = np.asarray(costs)
                        matching_np = None
                    else:
                        compile_ms, runtime_mean, runtime_std, result = _run_jax_solver(
                            solver_name,
                            source,
                            target,
                            repeat=args.repeat,
                            warmup=args.warmup,
                            chunk_size=args.chunk_size,
                            refine_radius=args.refine_radius,
                            coarse_shifts=args.coarse_shifts,
                            top_k=args.top_k,
                            subsample_stride=args.subsample_stride,
                        )
                        if solver_name in W2_SOLVERS:
                            costs, matching = result
                            costs_np = np.asarray(costs)
                            matching_np = np.asarray(matching)
                        else:
                            costs_np = np.asarray(result)
                            matching_np = None

                    if reference_costs_np is None:
                        abs_error = None
                        rel_error = None
                        pearson, spearman = float("nan"), float("nan")
                    else:
                        abs_error = np.abs(costs_np - reference_costs_np)
                        rel_error = abs_error / np.maximum(
                            np.abs(reference_costs_np), 1e-12
                        )
                        pearson, spearman = _correlations(costs_np, reference_costs_np)

                    row.update(
                        {
                            "status": "ok",
                            "skip_reason": "",
                            "compile_ms": compile_ms,
                            "runtime_ms_mean": runtime_mean,
                            "runtime_ms_std": runtime_std,
                            "throughput_slices_per_sec": directions / (runtime_mean / 1000.0),
                            "cost_mean": float(np.mean(costs_np)),
                            "cost_abs_error_mean": "N/A"
                            if abs_error is None
                            else float(np.mean(abs_error)),
                            "cost_abs_error_max": "N/A"
                            if abs_error is None
                            else float(np.max(abs_error)),
                            "cost_rel_error_mean": "N/A"
                            if rel_error is None
                            else float(np.mean(rel_error)),
                            "pearson_exact_w2": pearson,
                            "spearman_exact_w2": spearman,
                        }
                    )

                    if matching_np is None or reference_matchings_np is None:
                        row.update(
                            {
                                "matching_disagreement_mean": "N/A",
                                "matching_cost_abs_error_mean": "N/A",
                            }
                        )
                    else:
                        disagreement = np.mean(matching_np != reference_matchings_np, axis=1)
                        matching_costs = _matching_cost_batch(
                            source,
                            target,
                            jnp.asarray(matching_np, dtype=jnp.int32),
                        )
                        matching_costs_np = np.asarray(matching_costs)
                        row.update(
                            {
                                "matching_disagreement_mean": float(np.mean(disagreement)),
                                "matching_cost_abs_error_mean": float(
                                    np.mean(np.abs(matching_costs_np - reference_costs_np))
                                ),
                            }
                        )

                    rows.append(row)
                    print(
                        f"size={size} directions={directions} seed={seed} "
                        f"solver={solver_name} runtime={runtime_mean:.3f}ms "
                        f"abs_err={row.get('cost_abs_error_mean', 'N/A')}"
                    )

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with result_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    _write_summary([row for row in rows if row.get("status") == "ok"], summary_path)

    metadata = {
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "jax_version": jax.__version__,
        "backend": backend,
        "jax_platforms_env": os.environ.get("JAX_PLATFORMS"),
        "devices": device_label,
        "git_commit": _git_commit(),
        "pot": pot_status.__dict__,
        "w2_solvers": W2_SOLVERS,
        "cost_only_solvers": COST_ONLY_SOLVERS,
        "reference_solver": args.reference_solver,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")

    print(f"wrote {result_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {metadata_path}")


if __name__ == "__main__":
    main()
