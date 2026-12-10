"""Compare projected-angle circle matchings with exhaustive shifts and SciPy assignment."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# CPU only: this is a coupling-level diagnostic, no GPU required.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.circular_ot import (  # noqa: E402
    DEFAULT_COARSE_SHIFTS,
    DEFAULT_REFINE_RADIUS,
    DEFAULT_SUBSAMPLE_STRIDE,
    DEFAULT_TOP_K,
    circular_1d_ot_coarse_refine,
    circular_1d_ot_cyclic_exact,
)
from core.great_circle_projection import (  # noqa: E402
    project_to_great_circle_from_plane,
    sample_plane_directions_gs,
)
from datasets.sphere_datasets import sample_vmf_mixture_sd  # noqa: E402
from datasets.torus_datasets import (  # noqa: E402
    _make_low_rank_factor_loadings,
    _sample_low_rank_wrapped_gaussian_mixture_np,
)
from strategies.diagnostic_directions import (  # noqa: E402
    _sample_sparse_primitive_character_directions,
)

# Deployed coarse-to-fine settings.
PAPER_COARSE_SHIFTS = DEFAULT_COARSE_SHIFTS  # 256
PAPER_TOP_K = DEFAULT_TOP_K  # 4
PAPER_REFINE_RADIUS = DEFAULT_REFINE_RADIUS  # 16
PAPER_SUBSAMPLE_STRIDE = DEFAULT_SUBSAMPLE_STRIDE  # 2

# Paper dataset hyperparameters at D=1024.
SPHERE_DIM = 1024
SPHERE_N_MIXTURES = 4
SPHERE_KAPPA = 29155.82722486101  # sphere_sd_vmf2vmf_1024.yaml
TORUS_DIM = 1024
TORUS_N_MIXTURES = 4
TORUS_RANK = 4
TORUS_FACTOR_SCALE = 0.45
TORUS_NOISE_SCALE = 0.08
TORUS_CHAR_MAX_SUPPORT = 8  # representative sparse-character support cap


def _parse_csv_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


# ---------------------------------------------------------------------------
# Realistic projection-angle generation (sphere great circle / torus character)
# ---------------------------------------------------------------------------


def make_sphere_slice_angles(
    seed: int, n_points: int, n_slices: int, *, include_endpoints: bool = False
):
    """Source/target angles from S^1023 vMF mixtures, great-circle projected.

    Returns (source_angles, target_angles), each shape (n_slices, n_points),
    in [0, 2pi). Source and target use independent mixture means (vMF2vMF).
    """
    key = jax.random.PRNGKey(seed)
    k_src, k_tgt, k_planes = jax.random.split(key, 3)

    source_pts = sample_vmf_mixture_sd(
        k_src, n_samples=n_points, dim=SPHERE_DIM,
        n_mixtures=SPHERE_N_MIXTURES, kappa=SPHERE_KAPPA,
    )
    target_pts = sample_vmf_mixture_sd(
        k_tgt, n_samples=n_points, dim=SPHERE_DIM,
        n_mixtures=SPHERE_N_MIXTURES, kappa=SPHERE_KAPPA,
    )

    planes = sample_plane_directions_gs(k_planes, n_slices, SPHERE_DIM)  # (L, d, 2)

    def project(U):
        s = project_to_great_circle_from_plane(source_pts, U).theta
        t = project_to_great_circle_from_plane(target_pts, U).theta
        return s, t

    source_theta, target_theta = jax.vmap(project)(planes)  # (L, N) each, in (-pi, pi]
    source_angles = jnp.mod(source_theta, 2 * jnp.pi)
    target_angles = jnp.mod(target_theta, 2 * jnp.pi)
    angles = np.asarray(source_angles), np.asarray(target_angles)
    if include_endpoints:
        return angles, (np.asarray(source_pts), np.asarray(target_pts))
    return angles


def make_torus_slice_angles(
    seed: int, n_points: int, n_slices: int, *, include_endpoints: bool = False
):
    """Source/target angles from T^1024 low-rank wrapped-Gaussian mixtures.

    Projected by sparse primitive characters m.x mod 2pi. Returns
    (source_angles, target_angles), each shape (n_slices, n_points), in [0, 2pi).
    Source and target use independent mixture centers/loadings (LRWG2LRWG).
    """
    rng_src = np.random.default_rng(seed)
    rng_tgt = np.random.default_rng(seed + 10_000)

    source_pts, _, _ = _sample_low_rank_wrapped_gaussian_mixture_np(
        rng_src, n_samples=n_points, dim=TORUS_DIM,
        n_mixtures=TORUS_N_MIXTURES, rank=TORUS_RANK,
        factor_scale=TORUS_FACTOR_SCALE, noise_scale=TORUS_NOISE_SCALE,
    )
    target_pts, _, _ = _sample_low_rank_wrapped_gaussian_mixture_np(
        rng_tgt, n_samples=n_points, dim=TORUS_DIM,
        n_mixtures=TORUS_N_MIXTURES, rank=TORUS_RANK,
        factor_scale=TORUS_FACTOR_SCALE, noise_scale=TORUS_NOISE_SCALE,
    )

    key = jax.random.PRNGKey(seed + 7)
    indices, coeffs = _sample_sparse_primitive_character_directions(
        key=key, n_directions=n_slices, dim=TORUS_DIM,
        max_support_size=TORUS_CHAR_MAX_SUPPORT,
    )  # (L, k) each

    source_j = jnp.asarray(source_pts)
    target_j = jnp.asarray(target_pts)

    def project(idx, cf):
        sel_s = jnp.take(source_j, idx, axis=1)
        sel_t = jnp.take(target_j, idx, axis=1)
        s = jnp.mod(jnp.sum(sel_s * cf[None, :], axis=-1), 2 * jnp.pi)
        t = jnp.mod(jnp.sum(sel_t * cf[None, :], axis=-1), 2 * jnp.pi)
        return s, t

    source_angles, target_angles = jax.vmap(project)(indices, coeffs)  # (L, N) each
    angles = np.asarray(source_angles), np.asarray(target_angles)
    if include_endpoints:
        return angles, (np.asarray(source_pts), np.asarray(target_pts))
    return angles


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------

_coarse_vmap = jax.jit(
    jax.vmap(
        lambda s, t: circular_1d_ot_coarse_refine(
            s, t,
            coarse_shifts=PAPER_COARSE_SHIFTS,
            top_k=PAPER_TOP_K,
            refine_radius=PAPER_REFINE_RADIUS,
            subsample_stride=PAPER_SUBSAMPLE_STRIDE,
        )
    )
)
_cyclic_vmap = jax.jit(jax.vmap(circular_1d_ot_cyclic_exact))


def _circular_dist_sq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared shortest circular distance, NumPy (matches circular_distance)."""
    diff = np.abs(a - b)
    d = np.minimum(diff, 2.0 * np.pi - diff)
    return d * d


def scipy_circle_matching(
    source: np.ndarray, target: np.ndarray
) -> tuple[float, np.ndarray]:
    """Independent optimal 1D circular OT via Hungarian on N x N cost matrix.

    Equal-weight empirical circular OT is an assignment problem; linear_sum_
    assignment recovers the exact optimal coupling. Returns (W2^2 cost,
    matching) where matching[i] is the target index assigned to source i.
    cost = (1/N) sum_i circular_dist_sq(source_i, target_matching_i).
    """
    cost_matrix = _circular_dist_sq(source[:, None], target[None, :])  # (N, N)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    # row_ind is sorted 0..N-1; matching[row] = col.
    matching = np.empty(source.shape[0], dtype=np.int64)
    matching[row_ind] = col_ind
    cost = float(cost_matrix[row_ind, col_ind].mean())
    return cost, matching


def _matching_cost(
    source: np.ndarray, target: np.ndarray, matching: np.ndarray
) -> float:
    return float(_circular_dist_sq(source, target[matching]).mean())


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


@dataclass
class CellResult:
    manifold: str
    n: int
    n_slices: int
    n_scipy_slices: int
    seeds: list[int]
    # disagreement (miss-rate) means over slices x seeds
    miss_rate_vs_self: float
    miss_rate_vs_scipy: float
    # extra: disagreement between the two exact references themselves
    miss_rate_self_vs_scipy: float
    # cost relative error of coarse-to-fine vs each reference
    cost_relerr_vs_self: float
    cost_relerr_vs_scipy: float
    # cost relative error between the two exact references (sanity)
    cost_relerr_self_vs_scipy: float
    # wall-times (seconds), total over all slices x seeds for the cell
    time_coarse_s: float
    time_self_s: float
    time_scipy_s: float


def measure_cell(
    manifold: str, n: int, n_slices: int, seeds: list[int], scipy_slices: int
) -> CellResult:
    """Measure one (manifold, N, L) cell.

    coarse-to-fine vs self-exact is computed on all `n_slices` slices (cheap,
    JAX-vmapped). The independent scipy Hungarian cross-check is O(N^3) and is
    therefore evaluated only on the first `min(scipy_slices, n_slices)` slices.
    """
    angle_fn = (
        make_sphere_slice_angles if manifold == "sphere" else make_torus_slice_angles
    )
    n_scipy = min(scipy_slices, n_slices)

    miss_self, miss_scipy, miss_self_scipy = [], [], []
    relerr_self, relerr_scipy, relerr_self_scipy = [], [], []
    t_coarse = t_self = t_scipy = 0.0

    for seed in seeds:
        src, tgt = angle_fn(seed, n, n_slices)  # (L, N) each
        src_j = jnp.asarray(src)
        tgt_j = jnp.asarray(tgt)

        # coarse-to-fine (paper params), JAX-vmapped over slices
        t0 = time.perf_counter()
        coarse_cost, coarse_match = _coarse_vmap(src_j, tgt_j)
        jax.block_until_ready((coarse_cost, coarse_match))
        t_coarse += time.perf_counter() - t0
        coarse_cost = np.asarray(coarse_cost)
        coarse_match = np.asarray(coarse_match)

        # Evaluate the exact cyclic reference on every slice.
        t0 = time.perf_counter()
        self_cost, self_match = _cyclic_vmap(src_j, tgt_j)
        jax.block_until_ready((self_cost, self_match))
        t_self += time.perf_counter() - t0
        self_cost = np.asarray(self_cost)
        self_match = np.asarray(self_match)

        # independent scipy LSA, per slice (loop), only first n_scipy slices
        t0 = time.perf_counter()
        scipy_cost = np.empty(n_scipy, dtype=np.float64)
        scipy_match = np.empty((n_scipy, n), dtype=np.int64)
        for li in range(n_scipy):
            c, m = scipy_circle_matching(src[li], tgt[li])
            scipy_cost[li] = c
            scipy_match[li] = m
        t_scipy += time.perf_counter() - t0

        # --- miss-rates (fraction of points whose matched target differs) ---
        miss_self.append(np.mean(coarse_match != self_match, axis=1))  # all slices
        miss_scipy.append(
            np.mean(coarse_match[:n_scipy] != scipy_match, axis=1)
        )  # scipy subset
        miss_self_scipy.append(
            np.mean(self_match[:n_scipy] != scipy_match, axis=1)
        )

        # --- cost relative errors (use realized matching cost for fairness) ---
        coarse_realized = np.array(
            [_matching_cost(src[li], tgt[li], coarse_match[li]) for li in range(n_slices)]
        )
        self_realized = np.array(
            [_matching_cost(src[li], tgt[li], self_match[li]) for li in range(n_slices)]
        )
        denom_self = np.maximum(np.abs(self_realized), 1e-12)
        denom_scipy = np.maximum(np.abs(scipy_cost), 1e-12)
        relerr_self.append(np.abs(coarse_realized - self_realized) / denom_self)
        relerr_scipy.append(
            np.abs(coarse_realized[:n_scipy] - scipy_cost) / denom_scipy
        )
        relerr_self_scipy.append(
            np.abs(self_realized[:n_scipy] - scipy_cost) / denom_scipy
        )

    def _flat_mean(chunks: list[np.ndarray]) -> float:
        return float(np.concatenate(chunks).mean())

    return CellResult(
        manifold=manifold,
        n=n,
        n_slices=n_slices,
        n_scipy_slices=n_scipy,
        seeds=seeds,
        miss_rate_vs_self=_flat_mean(miss_self),
        miss_rate_vs_scipy=_flat_mean(miss_scipy),
        miss_rate_self_vs_scipy=_flat_mean(miss_self_scipy),
        cost_relerr_vs_self=_flat_mean(relerr_self),
        cost_relerr_vs_scipy=_flat_mean(relerr_scipy),
        cost_relerr_self_vs_scipy=_flat_mean(relerr_self_scipy),
        time_coarse_s=t_coarse,
        time_self_s=t_self,
        time_scipy_s=t_scipy,
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=_parse_csv_ints, default=[128, 256, 512])
    parser.add_argument(
        "--slices", type=_parse_csv_ints, default=[128],
        help="Number of slice directions per point batch.",
    )
    parser.add_argument("--seeds", type=_parse_csv_ints, default=[200, 201, 202, 203, 204])
    parser.add_argument(
        "--scipy-slices", type=int, default=8,
        help=(
            "Number of slices used for the independent scipy Hungarian "
            "cross-check (O(N^3) per slice). The coarse-vs-self-exact "
            "comparison still uses all --slices."
        ),
    )
    parser.add_argument(
        "--manifolds", type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=["sphere", "torus"],
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/circle_ot_realtrain_disagreement"),
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    print(f"JAX devices: {jax.devices()}")
    print(
        f"coarse-to-fine paper params: coarse_shifts={PAPER_COARSE_SHIFTS} "
        f"top_k={PAPER_TOP_K} refine_radius={PAPER_REFINE_RADIUS} "
        f"subsample_stride={PAPER_SUBSAMPLE_STRIDE}"
    )
    print(f"sizes={args.sizes} slices={args.slices} seeds={args.seeds} "
          f"manifolds={args.manifolds}\n")

    results: list[CellResult] = []
    for manifold in args.manifolds:
        for n_slices in args.slices:
            for n in args.sizes:
                print(f"--- {manifold} N={n} L={n_slices} "
                      f"(seeds={args.seeds}, scipy_slices={args.scipy_slices}) ---",
                      flush=True)
                wall0 = time.perf_counter()
                res = measure_cell(manifold, n, n_slices, args.seeds, args.scipy_slices)
                wall = time.perf_counter() - wall0
                results.append(res)
                print(
                    f"  miss-rate vs self-exact (L={res.n_slices}) = "
                    f"{res.miss_rate_vs_self:.4%} | "
                    f"vs scipy (L={res.n_scipy_slices}) = {res.miss_rate_vs_scipy:.4%} | "
                    f"self-vs-scipy = {res.miss_rate_self_vs_scipy:.4%}"
                )
                print(
                    f"  cost relerr vs self = {res.cost_relerr_vs_self:.3e} | "
                    f"vs scipy = {res.cost_relerr_vs_scipy:.3e}"
                )
                print(
                    f"  wall(cell)={wall:.1f}s  coarse={res.time_coarse_s:.2f}s  "
                    f"self-exact={res.time_self_s:.2f}s  scipy={res.time_scipy_s:.2f}s",
                    flush=True,
                )

    # write JSON + a readable table
    json_path = args.output_dir / "results.json"
    rows = [
        {
            "manifold": r.manifold,
            "N": r.n,
            "L": r.n_slices,
            "L_scipy": r.n_scipy_slices,
            "seeds": r.seeds,
            "miss_rate_vs_self_exact": r.miss_rate_vs_self,
            "miss_rate_vs_scipy": r.miss_rate_vs_scipy,
            "miss_rate_self_vs_scipy": r.miss_rate_self_vs_scipy,
            "cost_relerr_vs_self_exact": r.cost_relerr_vs_self,
            "cost_relerr_vs_scipy": r.cost_relerr_vs_scipy,
            "cost_relerr_self_vs_scipy": r.cost_relerr_self_vs_scipy,
            "time_coarse_s": r.time_coarse_s,
            "time_self_exact_s": r.time_self_s,
            "time_scipy_s": r.time_scipy_s,
        }
        for r in results
    ]
    meta = {
        "coarse_shifts": PAPER_COARSE_SHIFTS,
        "top_k": PAPER_TOP_K,
        "refine_radius": PAPER_REFINE_RADIUS,
        "subsample_stride": PAPER_SUBSAMPLE_STRIDE,
        "sphere": {"dim": SPHERE_DIM, "n_mixtures": SPHERE_N_MIXTURES,
                   "kappa": SPHERE_KAPPA},
        "torus": {"dim": TORUS_DIM, "n_mixtures": TORUS_N_MIXTURES,
                  "rank": TORUS_RANK, "factor_scale": TORUS_FACTOR_SCALE,
                  "noise_scale": TORUS_NOISE_SCALE,
                  "char_max_support": TORUS_CHAR_MAX_SUPPORT},
        "jax_version": jax.__version__,
        "devices": str(jax.devices()),
    }
    json_path.write_text(json.dumps({"meta": meta, "rows": rows}, indent=2) + "\n")

    # markdown table
    md = ["| manifold | N | L | L_scipy | miss% vs self-exact | miss% vs scipy | "
          "self-vs-scipy% | cost relerr vs self | cost relerr vs scipy | "
          "coarse s | self-exact s | scipy s |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        md.append(
            f"| {r.manifold} | {r.n} | {r.n_slices} | {r.n_scipy_slices} | "
            f"{r.miss_rate_vs_self:.3%} | {r.miss_rate_vs_scipy:.3%} | "
            f"{r.miss_rate_self_vs_scipy:.3%} | "
            f"{r.cost_relerr_vs_self:.2e} | {r.cost_relerr_vs_scipy:.2e} | "
            f"{r.time_coarse_s:.2f} | {r.time_self_s:.2f} | {r.time_scipy_s:.2f} |"
        )
    md_path = args.output_dir / "summary.md"
    md_path.write_text("\n".join(md) + "\n")

    print(f"\nwrote {json_path}")
    print(f"wrote {md_path}")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
