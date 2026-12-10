"""Synchronized endpoint-cost and construction-time comparisons on matched batches."""
from functools import partial
from pathlib import Path
import json
import time
import warnings
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import ot
from scipy.optimize import linear_sum_assignment

from datasets.sphere_datasets import sample_vmf_mixture_sd
from datasets.timing_torus import _sample_low_rank_wrapped_gaussian_mixture_np, _source_target_rngs
from measurement import measure, permutation_evidence, score, validate_permutation
from rw_matching import key_seed, timed_walk
from strategies.geodesic_slice_sd import compute_geodesic_slice_sd_min_matching
from strategies.timed_sinkhorn import make_timed_sinkhorn
from core.manifolds.flat_torus import pairwise_squared_geodesic_cost_matrix
from torsions import normalized_cost

# Part of the published RNG key, including its original spelling.
KEY_NAMESPACE = "min_compute_matched_pareto_gpuwsl_v1"


def key_for(seed, *parts):
    key = jax.random.PRNGKey(seed)
    for part in parts:
        token = zlib.crc32(part.encode()) if isinstance(part, str) else int(part)
        key = jax.random.fold_in(key, token & 0xffffffff)
    return key


def endpoint_batch(manifold, seed, size, profile, archived_prefix=None):
    full = profile == "paper"
    dim, count, prefix = (1024, 100000, 8192) if full else (8, 256, size)
    law = "sphere_vmf2vmf" if manifold == "sphere" else "torus_lrwg2lrwg"
    # The original timing batches were generated on CPU, then staged on GPU.
    with jax.default_device(jax.devices("cpu")[0]):
        if manifold == "sphere":
            keys = jax.random.split(jax.random.PRNGKey(seed), 3)[1:]
            pools = [np.asarray(sample_vmf_mixture_sd(k, count, dim, 4,
                                  29155.82722486101 if full else 200.)) for k in keys]
        else:
            pools = [_sample_low_rank_wrapped_gaussian_mixture_np(rng, n_samples=count, dim=dim,
                        n_mixtures=4, rank=4, factor_scale=0.45, noise_scale=0.08)[0]
                     for rng in _source_target_rngs(seed)]
        keys = jax.random.split(key_for(seed, KEY_NAMESPACE, law, dim, prefix, "points"))
        result = []
        for side, (pool, key) in enumerate(zip(pools, keys)):
            offset = int(count * .8) + int(count * .1)
            indices = offset + np.asarray(jax.random.choice(key, count-offset, (prefix,), replace=False))
            if size > prefix:
                available = np.ones(count, dtype=bool)
                available[indices] = False
                rng = np.random.default_rng([20261011, seed, int(manifold == "torus"), side])
                extra = rng.choice(np.flatnonzero(available), 32768-prefix, replace=False)
                indices = np.concatenate((indices, extra[:size-prefix]))
            points = np.ascontiguousarray(pool[indices], dtype=np.float32)
            if archived_prefix is not None:
                recorded = archived_prefix[side]
                if not np.allclose(points[:prefix], recorded, atol=1e-6, rtol=0):
                    raise ValueError("Reconstructed timing inputs differ from the archived 8,192-point prefix")
                points[:prefix] = recorded
            result.append(points)
    return law, result


@partial(jax.jit, static_argnums=2)
def cost_f64(source, target, manifold):
    x, y = source.astype(jnp.float64), target.astype(jnp.float64)
    if manifold == "sphere":
        return jnp.arccos(jnp.clip(x @ y.T, -1., 1.))**2
    return pairwise_squared_geodesic_cost_matrix(x, y)


def exact_reference(x, y, manifold, method):
    n = len(x)
    diagnostics = {}
    with jax.experimental.enable_x64():
        cost_f64(x,y,manifold).block_until_ready()
        start = time.perf_counter()
        c = np.asarray(cost_f64(x,y,manifold), order="C")
        solver_start = time.perf_counter()
        if method == "scipy":
            rows, cols = linear_sum_assignment(c)
            solver_s = time.perf_counter() - solver_start
            p = np.empty(n, np.int32)
            p[rows] = cols
        else:
            w, target_w = np.full(n, 1/n), np.full(n, 1/n)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                plan, log = ot.emd(w, target_w, c, numItermax=10**12, numThreads=1, log=True)
            solver_s = time.perf_counter() - solver_start
            p = plan.argmax(axis=1).astype(np.int32)
        device_perm = jnp.asarray(p)
        device_perm.block_until_ready()
        elapsed = time.perf_counter()-start
    p = validate_permutation(p, n)
    optimum = float(c[np.arange(n), p].mean())
    if method == "pot":
        u, v = np.asarray(log["u"]), np.asarray(log["v"])
        tol = 1e-8 * max(1., c.max(), optimum)
        min_reduced = min((c[i:i+256]-u[i:i+256,None]-v[None,:]).min() for i in range(0,n,256))
        marginal = max(abs(plan.sum(0) - w).max(), abs(plan.sum(1) - w).max())
        dual = float(w @ u + target_w @ v)
        nonzero = int(np.count_nonzero(plan))
        diagnostics = dict(result_code=int(log["result_code"]), log_warning_present=bool(log["warning"]),
                           captured_warning_count=len(caught), nonzero_count=nonzero,
                           marginal_error=float(marginal), primal_cost=optimum, dual_cost=dual,
                           primal_dual_gap=optimum-dual, min_reduced_cost=float(min_reduced))
        if (log["result_code"] != 1 or log["warning"] or caught or nonzero != n
                or not np.isfinite(plan).all() or plan.min() < -1e-12 or marginal > 1e-12
                or not np.allclose(plan[np.arange(n), p], w, atol=1e-10, rtol=0)
                or abs(optimum - dual) > tol or min_reduced < -tol):
            raise ValueError("POT optimality or marginal check failed")
    if not 0 < solver_s <= elapsed:
        raise ValueError("Invalid exact solver timing interval")
    return p, optimum, float(c.mean()), elapsed, solver_s, diagnostics


@jax.jit
def soft_plan_check(plan):
    n = plan.shape[0]
    error = n * jnp.maximum(jnp.max(jnp.abs(plan.sum(0) - 1/n)),
                            jnp.max(jnp.abs(plan.sum(1) - 1/n)))
    return error, jnp.all(jnp.isfinite(plan)) & (plan.min() >= 0) & (plan.sum() > 0)


def geoslim_call(manifold, law, x, y, seed, slices):
    parts = KEY_NAMESPACE, law, len(x), "min_direction_pool"
    if manifold == "torus":
        walk_seed = key_seed(key_for(seed, *parts))
        return lambda: timed_walk(x, y, walk_seed, slices)

    # Both the derived key and the compiled Haar-frame draw used legacy Threefry.
    with jax.threefry_partitionable(False):
        frame_key = key_for(seed, *parts)

    def spherical_matching():
        with jax.threefry_partitionable(False):
            return compute_geodesic_slice_sd_min_matching({}, x, y, None, 0, 0, "", slices, 0., 1., frame_key)
    return spherical_matching


def run_timing(manifold, size, seed, profile, out, endpoints_dir=None):
    cell = f"{manifold}_N{size}_b{seed-7300:02d}"
    law = "sphere_vmf2vmf" if manifold == "sphere" else "torus_lrwg2lrwg"
    def read_points(directory, n):
        with np.load(directory / f"{law}_N{n}_b{seed-7300:02d}.npz", allow_pickle=False) as inputs:
            x, y = inputs["source"], inputs["target"]
        if x.shape != (n, 1024) or y.shape != x.shape or x.dtype != np.float32 or y.dtype != np.float32:
            raise ValueError(f"Unexpected archived endpoint shape or type in {cell}")
        return x, y

    if endpoints_dir is not None:
        xh, yh = read_points(endpoints_dir, size)
    elif profile == "paper" and 7300 <= seed <= 7305:
        directory = Path(__file__).resolve().parents[1] / "replay_inputs" / "table6" / "exchange" / "points"
        original = read_points(directory, 8192)
        if size == 8192:
            xh, yh = original
        else:
            _, (xh, yh) = endpoint_batch(manifold, seed, size, profile, archived_prefix=original)
    else:
        _, (xh, yh) = endpoint_batch(manifold, seed, size, profile)
    def permutation_key(method):
        suffix = "hardened_sinkhorn" if method == "sinkhorn" else method
        return f"{cell}_{suffix}"
    permutations = {}
    checks = {}
    x,y = jnp.asarray(xh),jnp.asarray(yh)
    jax.block_until_ready((x,y))
    reference = anchor = None
    rows = []
    slices = 256 if profile == "paper" else 4
    exact_methods = ("pot",) if profile == "paper" and size == 16384 else ("scipy", "pot")
    for method in exact_methods:
        p, value, anchor, elapsed, solver_s, diagnostics = exact_reference(x,y,manifold,method)
        permutations[permutation_key(method)] = p
        direct = score(manifold,xh,yh,p)
        if not np.isclose(value, direct, atol=1e-8, rtol=1e-8):
            raise ValueError("Exact cost differs from original-space validation")
        if reference is not None and not np.isclose(value, reference, atol=1e-8, rtol=1e-8):
            raise ValueError("SciPy and POT disagree")
        reference = value
        rows.append(dict(method=method,endpoint_cost=value,seconds=elapsed,solver_s=solver_s,excess_percent=0.0,
                         float64_check_cost=direct, **diagnostics))
    solve = make_timed_sinkhorn(manifold, 200)
    identity = jax.jit(lambda: jnp.arange(size, dtype=jnp.int32))
    geoslim = geoslim_call(manifold, law, x, y, seed, slices)
    for method, call in (("independent",identity), ("sinkhorn",lambda: solve(x,y,jnp.float32(.05))),
                         ("geoslim",geoslim)):
        def check(output):
            raw = output[0] if method == "sinkhorn" else output
            _, evidence = permutation_evidence(raw, size)
            if method == "sinkhorn":
                error, valid = soft_plan_check(output[1])
                if not bool(valid) or not np.isfinite(float(error)):
                    raise ValueError("Invalid soft Sinkhorn plan")
                evidence.update(scaled_marginal_error=float(error), ott_converged=bool(output[3]),
                                iterations=int(output[2]), effective_epsilon=float(output[4]))
            return evidence

        result, timing = measure(call, repeats=3 if profile == "paper" else 1,
                                 check=check, synchronize=jax.block_until_ready)
        p = validate_permutation(result[0] if method == "sinkhorn" else result, size)
        permutations[permutation_key(method)] = p
        checks[method] = timing["checks"]
        extra = {f"warm_{i}_seconds": sec for i, sec in enumerate(timing["times_s"], start=1)}
        if method == "sinkhorn":
            extra["sinkhorn_max_scaled_marginal_error"] = max(v["scaled_marginal_error"] for v in checks[method])
            extra["sinkhorn_ott_converged_calls"] = sum(v["ott_converged"] for v in checks[method])
            extra["sinkhorn_marginal_check_passed"] = extra["sinkhorn_max_scaled_marginal_error"] <= 1e-4
        value = score(manifold,xh,yh,p)
        if value < reference-1e-8*max(1.,abs(reference)):
            raise ValueError("Permutation scored below the exact assignment")
        rows.append(dict(method=method,endpoint_cost=value,first_call_seconds=timing["first_call_s"],
                         seconds=timing["median_s"],excess_percent=normalized_cost(value,reference,anchor), **extra))
    device = jax.devices()[0]
    for row in rows:
        perm = permutations[permutation_key(row["method"])]
        if "float64_check_cost" not in row:
            with jax.experimental.enable_x64():
                xx, yy = x.astype(jnp.float64), y[perm].astype(jnp.float64)
                if manifold == "sphere":
                    distance = jnp.arccos(jnp.clip((xx * yy).sum(-1), -1., 1.))
                    checked = jnp.mean(distance ** 2)
                else:
                    delta = yy - xx
                    checked = jnp.mean(jnp.sum(jnp.arctan2(jnp.sin(delta), jnp.cos(delta)) ** 2, axis=-1))
                row["float64_check_cost"] = float(checked)
        error = abs(row["endpoint_cost"] - row["float64_check_cost"])
        tol = 1e-8 * max(1., abs(row["endpoint_cost"]))
        if error > tol:
            raise ValueError(f"Endpoint cost cross-check failed for {row['method']}")
        row.update(permutation_valid=True, cost_abs_error=error, cost_tolerance=tol, cost_check_passed=True)
        row.update(backend=device.platform,device=device.device_kind,
                   manifold=manifold,n=size,seed=seed,optimal_cost=reference,independent_mean=anchor,
                   slices=slices,dimension=x.shape[1],permutation_key=permutation_key(row["method"]))
    np.savez_compressed(out / f"{cell}_permutations.npz", **permutations)
    (out / f"{cell}_calls.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
    return rows
