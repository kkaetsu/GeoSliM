"""ot_geodesic_sphere_sd マッチング（S^d測地線距離 + Sinkhorn OT + Greedy Argmax）.

S^d上の測地線距離（arccos内積）をコスト行列として
OTT-JAX Sinkhorn正則化OTで輸送計画を計算し、greedy argmaxでマッチング抽出。

geodesic_otのS²版と異なり、任意次元の球面S^dに対応。
ot_geodesic_torusのトーラス版と同じ構造で、コスト行列計算のみが異なる。
"""

from functools import partial

import jax
import jax.numpy as jnp

from ott.geometry import geometry
from ott.problems.linear import linear_problem
from ott.solvers.linear import sinkhorn

from strategies.shared_matching import greedy_argmax_matching


def _build_geodesic_cost_matrix_sphere(
    source: jnp.ndarray, target: jnp.ndarray
) -> jnp.ndarray:
    """S^d測地線距離²のN×Mコスト行列を構築.

    dist(x, y) = arccos(clip(⟨x, y⟩, -1, 1))
    cost = dist²

    Args:
        source: (N, d) ソース点群 on S^{d-1}
        target: (M, d) ターゲット点群 on S^{d-1}

    Returns:
        (N, M) 測地線距離の二乗行列
    """
    # (N, M) 内積行列
    dots = jnp.einsum("nd,md->nm", source, target)
    dists = jnp.arccos(jnp.clip(dots, -1.0, 1.0))
    return dists ** 2


@partial(
    jax.jit,
    static_argnames=(
        "n_eigenfunctions",
        "secondary_iters",
        "weight_type",
        "iter_budget",
    ),
)
def compute_ot_geodesic_sphere_sd_matching(
    geom_dict,
    source: jnp.ndarray,
    target: jnp.ndarray,
    spectral_weights: jnp.ndarray,
    n_eigenfunctions: int,
    secondary_iters: int,
    weight_type: str,
    iter_budget: int,
    eps: float,
    tau_temperature: float,
    key: jax.Array,
) -> jnp.ndarray:
    """S^d測地線距離によるSinkhorn OTマッチング.

    S^d上の測地線距離² = arccos(⟨x,y⟩)² をコスト行列として
    OTT-JAX Sinkhornで輸送計画を計算し、greedy argmaxで全単射マッチングを抽出。

    Args:
        geom_dict: 幾何辞書（manifold_type="sphere_sd"）
        source: ソース点群 (N, d) on S^{d-1}
        target: ターゲット点群 (N, d) on S^{d-1}
        spectral_weights: 未使用（統一シグネチャ）
        n_eigenfunctions: 未使用（統一シグネチャ、static）
        secondary_iters: 未使用（統一シグネチャ、static）
        weight_type: 未使用（統一シグネチャ、static）
        iter_budget: Sinkhorn固定反復数（static）
        eps: Sinkhorn正則化パラメータ
        tau_temperature: 未使用（統一シグネチャ）
        key: 未使用（統一シグネチャ）

    Returns:
        マッチングインデックス (N,) int32
    """
    del geom_dict, spectral_weights, n_eigenfunctions, secondary_iters, weight_type
    del tau_temperature, key

    # 1. S^d測地線距離²のコスト行列
    cost_matrix = _build_geodesic_cost_matrix_sphere(source, target)

    # 2. Sinkhorn OT（OTT-JAX）
    geom = geometry.Geometry(cost_matrix=cost_matrix, epsilon=eps)
    prob = linear_problem.LinearProblem(geom)
    # OTT-JAX stops early by default.  For runtime comparisons we need
    # `iter_budget` to mean "run exactly this many Sinkhorn iterations".
    solver = sinkhorn.Sinkhorn(
        min_iterations=iter_budget,
        max_iterations=iter_budget,
    )
    ot_output = solver(prob)
    transport_plan = ot_output.matrix  # (N, N)

    # 3. Greedy argmax → 全単射マッチング
    return greedy_argmax_matching(transport_plan).astype(jnp.int32)
