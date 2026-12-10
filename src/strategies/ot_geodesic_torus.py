"""ot_geodesic_torus マッチング（T^n測地線距離² + Sinkhorn OT + Greedy Argmax）.

フラットトーラスT^nの測地線距離²をコスト行列として
OTT-JAX Sinkhorn正則化OTで輸送計画を計算し、greedy argmaxでマッチング抽出。

hungarian_geodesic_torusの近似版（O(N²)、Hungarianの O(N³) より高速）。
"""

from functools import partial

import jax
import jax.numpy as jnp

from core.constants import DEFAULT_SINKHORN_THRESHOLD
from core.manifolds.flat_torus import pairwise_squared_geodesic_cost_matrix
from ott.geometry import geometry
from ott.problems.linear import linear_problem
from ott.solvers.linear import sinkhorn

from strategies.shared_matching import greedy_argmax_matching


def _build_geodesic_cost_matrix(source: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
    """T^n測地線距離²のN×Nコスト行列を構築.

    `target[None, :, :] - source[:, None, :]` を一括で作ると
    high-dimensional 設定で (N, N, d) の巨大中間が発生する。
    ここでは次元方向に scan して (N, N) accumulator だけを保持する。

    Args:
        source: (N, d) ソース点群 on [0, 2π)^d
        target: (N, d) ターゲット点群 on [0, 2π)^d

    Returns:
        (N, N) 測地線距離の二乗行列
    """
    return pairwise_squared_geodesic_cost_matrix(source, target)


def _build_sinkhorn_problem(cost_matrix: jnp.ndarray, eps: float) -> linear_problem.LinearProblem:
    """Build a scale-normalized Sinkhorn problem for high-dimensional torus costs."""
    n, m = cost_matrix.shape
    dtype = cost_matrix.dtype
    a = jnp.ones(n, dtype=dtype) / n
    b = jnp.ones(m, dtype=dtype) / m
    geom = geometry.Geometry(
        cost_matrix=cost_matrix,
        epsilon=eps,
        relative_epsilon="mean",
    )
    return linear_problem.LinearProblem(geom, a=a, b=b)


@partial(
    jax.jit,
    static_argnames=(
        "n_eigenfunctions",
        "secondary_iters",
        "weight_type",
        "iter_budget",
    ),
)
def compute_ot_geodesic_torus_matching(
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
    """T^n測地線距離²によるSinkhorn OTマッチング.

    フラットトーラスの閉形式測地線距離²をコスト行列として
    OTT-JAX Sinkhornで輸送計画を計算し、greedy argmaxで全単射マッチングを抽出。

    Args:
        geom_dict: 幾何辞書（manifold_type="torus"）
        source: ソース点群 (N, d) on [0, 2π)^d
        target: ターゲット点群 (N, d) on [0, 2π)^d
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
    del spectral_weights, n_eigenfunctions, secondary_iters, weight_type
    del tau_temperature, key

    # 1. T^n測地線距離²のコスト行列
    cost_matrix = _build_geodesic_cost_matrix(source, target)

    # 2. Sinkhorn OT（OTT-JAX）
    # T^d の二乗測地線コストは次元にほぼ比例するため、absolute eps=0.05
    # のままだと 1024d で過小正則化になる。generic geodesic OT と同じく
    # mean cost に対する相対 epsilon として解く。
    prob = _build_sinkhorn_problem(cost_matrix, eps)
    # OTT-JAX stops early by default.  For runtime comparisons we need
    # `iter_budget` to mean "run exactly this many Sinkhorn iterations".
    solver = sinkhorn.Sinkhorn(
        min_iterations=iter_budget,
        max_iterations=iter_budget,
        threshold=DEFAULT_SINKHORN_THRESHOLD,
        lse_mode=True,
    )
    ot_output = solver(prob)
    transport_plan = ot_output.matrix  # (N, N)

    # 3. Greedy argmax → 全単射マッチング
    return greedy_argmax_matching(transport_plan).astype(jnp.int32)
