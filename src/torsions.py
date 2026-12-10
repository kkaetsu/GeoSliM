"""SidechainNet General to Pre-Pro. Inputs are two pools in degrees."""
import zlib
from fractions import Fraction

import numpy as np
from scipy.optimize import linear_sum_assignment

from random_walk import sample_walk_characters
from torus_full_support import exact_float_phases_degrees

TAU = 2 * np.pi


def matched_batch(source, target, size, seed):
    if {str(c)[:4].lower() for c in source["chain_id"]} & {str(c)[:4].lower() for c in target["chain_id"]}:
        raise ValueError("The two endpoint pools share PDB accessions")
    classes = sorted(set(source["aa"]) & set(target["aa"]))
    capacity = np.array([min(np.sum(source["aa"] == a), np.sum(target["aa"] == a)) for a in classes])
    if size > capacity.sum():
        raise ValueError(f"Batch size {size} exceeds matched capacity {capacity.sum()}")
    desired = size * capacity / capacity.sum()
    counts = np.floor(desired).astype(int)
    counts[np.argsort(-(desired-counts), kind="stable")[:size-counts.sum()]] += 1
    rng = np.random.default_rng([20261012, zlib.crc32(b"protein"), seed])
    left, right = [], []
    for aa, count in zip(classes, counts):
        left.extend(rng.choice(np.flatnonzero(source["aa"] == aa), count, replace=False))
        right.extend(rng.choice(np.flatnonzero(target["aa"] == aa), count, replace=False))
    return source["degrees"][rng.permutation(left)], target["degrees"][rng.permutation(right)]


def normalized_cost(cost, optimum, anchor):
    if not anchor > optimum:
        raise ValueError("Normalized excess cost requires the independent mean to exceed the optimum")
    return 100 * (cost-optimum) / (anchor-optimum)


def projections(points, characters, circular):
    if max(sum(abs(c) for _, c in ch) for ch in characters) > 2**20:
        if circular:
            return np.asarray(exact_float_phases_degrees(points, characters))
        exact = [[Fraction.from_float(float(x)) for x in row] for row in points]
        return np.asarray([[sum(c*row[i] for i,c in ch) for row in exact] for ch in characters], dtype=object)
    directions = np.zeros((len(characters), points.shape[1]))
    for k, entries in enumerate(characters):
        for i, c in entries:
            directions[k, i] = c
    values = directions @ points.T
    return values % 360 if circular else values


def run_torsions(data_dir, size, slices, seed):
    with np.load(data_dir/"protein_general.npz") as a, np.load(data_dir/"protein_prepro.npz") as b:
        x, y = matched_batch(a, b, size, seed)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite angle")
    costs = np.square(np.deg2rad((x[:, None] - y[None, :] + 180) % 360 - 180)).sum(axis=-1)
    row, col = linear_sum_assignment(costs)
    optimum, anchor = float(costs[row, col].mean()), float(costs.mean())
    seed_pool = seed + zlib.crc32(b"protein")
    characters = sample_walk_characters(seed_pool, slices, 2)
    results = []
    for method in ("geoslim", "same_direction_linear", "periodic_linear", "raw_linear"):
        if method in ("geoslim", "same_direction_linear"):
            a, b = (projections(v, characters, method == "geoslim") for v in (x, y))
        else:
            periodic = method == "periodic_linear"
            rng = np.random.default_rng([seed_pool, 102 if periodic else 101])
            directions = rng.normal(size=(slices, 4 if periodic else 2))
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            def embed(v):
                angles = np.deg2rad(v)
                return np.stack((np.cos(angles), np.sin(angles)), axis=-1).reshape(size, 4)
            a, b = (directions @ (embed(v) if periodic else v).T for v in (x, y))
        if method == "geoslim":
            candidates = [circle_exact(np.deg2rad(ai), np.deg2rad(bi))[0] for ai, bi in zip(a,b)]
        else:
            candidates = rank_match(a, b)
        best_cost, best = np.inf, None
        for i, perm in enumerate(candidates):
            if not np.array_equal(np.sort(perm), np.arange(size)):
                raise ValueError("Invalid candidate permutation")
            cost = costs[row, perm].mean()
            if cost < best_cost:
                best_cost, best = float(cost), i
        results.append(dict(method=method, n=size, slices=slices, seed=seed, candidate=best,
                            endpoint_cost=best_cost, optimal_cost=optimum, independent_mean=anchor,
                            excess_percent=normalized_cost(best_cost, optimum, anchor)))
    return results


def circle_exact(a, b):
    """All cyclic shifts, equivalent to the archived JAX exact helper."""
    n = len(a)
    ix, iy = np.argsort(a, kind='stable'), np.argsort(b, kind='stable')
    positions = (np.arange(n)[:, None] + np.arange(n)[None, :]) % n
    distance = np.abs(a[ix][None, :] - b[iy][positions])
    values = np.mean(np.minimum(distance, TAU - distance)**2, axis=1)
    shift = int(np.argmin(values))
    p = np.empty(n, dtype=np.int64)
    p[ix] = iy[(np.arange(n) + shift) % n]
    return p, float(values[shift])


def rank_match(a, b):
    p = np.empty(a.shape, dtype=np.int64)
    for k in range(len(a)):
        p[k, np.argsort(a[k], kind='stable')] = np.argsort(b[k], kind='stable')
    return p
