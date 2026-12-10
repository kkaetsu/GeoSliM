"""Haar great-circle projections and original-space candidate selection."""
from functools import partial

import jax
import jax.numpy as jnp

from core.circular_ot import circular_1d_ot
from core.great_circle_projection import sample_plane_directions_gs
from strategies.shared_matching import sphere_pairwise_dist_sq


def _project_to_great_circle_sd(
    points: jnp.ndarray,
    subspace: jnp.ndarray,
) -> jnp.ndarray:
    """S^d上の点を2次元部分空間で定義される大円に射影し角度を返す.

    subspace = (u, v) で張られる平面との交差が大円となる。
    arctan2は非正規化ベクトルで動作するため、射影後の正規化は不要。

    Args:
        points: S^d上の点群 (N, d)
        subspace: (d, 2) 正規直交2フレーム（Stiefel V_{d,2} の1要素）

    Returns:
        angles: (N,) ∈ [0, 2π)
    """
    # (N, 2) = (N, d) @ (d, 2)
    y = points @ subspace
    angles = jnp.mod(jnp.arctan2(y[:, 1], y[:, 0]), 2 * jnp.pi)
    return angles


def _sphere_ambient_cost_for_matching(
    source: jnp.ndarray,
    target: jnp.ndarray,
    matching: jnp.ndarray,
) -> jnp.ndarray:
    """1 matching の球面 ambient 測地線コストを直接計算する."""
    matched_target = target[matching]
    return jnp.mean(sphere_pairwise_dist_sq(source, matched_target))


def _great_circle_matching_and_costs(
    source: jnp.ndarray,
    target: jnp.ndarray,
    subspace: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """1大円方向で projection + circular OT + ambient cost まで実行する."""
    src_angles = _project_to_great_circle_sd(source, subspace)
    tgt_angles = _project_to_great_circle_sd(target, subspace)
    slice_cost, matching = circular_1d_ot(src_angles, tgt_angles)
    ambient_cost = _sphere_ambient_cost_for_matching(source, target, matching)
    return matching, slice_cost, ambient_cost


@partial(jax.jit, static_argnames=("n_directions",))
def _compute_great_circle_min_candidates(
    source: jnp.ndarray,
    target: jnp.ndarray,
    key: jax.Array,
    n_directions: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """全大円方向で projection + circular OT + ambient cost をまとめて計算する."""
    d = source.shape[-1]

    directions = sample_plane_directions_gs(key, n_directions, d)

    return jax.vmap(
        lambda subspace: _great_circle_matching_and_costs(source, target, subspace)
    )(directions)


def compute_geodesic_slice_sd_min_matching(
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
    """S^d大円スライス + minマッチング（ambient空間測地線コスト最小方向を選択）.

    L方向の大円でスライスし、各方向で1D circular OTを解いた後、
    各マッチングのambient空間測地線コスト mean(C[arange(N), π_l]) を計算して
    最小コストの方向を採用する。

    Args:
        geom_dict: 幾何情報辞書（未使用）
        source: S^d上のソース点 (N, d)
        target: S^d上のターゲット点 (N, d)
        spectral_weights: 未使用（統一シグネチャ）
        n_eigenfunctions: 未使用（統一シグネチャ）
        secondary_iters: 未使用（統一シグネチャ）
        weight_type: 未使用（統一シグネチャ）
        iter_budget: スライス方向数 L
        eps: 未使用（統一シグネチャ）
        tau_temperature: 未使用（統一シグネチャ）
        key: PRNGキー（大円方向のサンプリング用）

    Returns:
        matching: (N,) ambient空間コスト最小方向のマッチングインデックス (int32)
    """
    if source.shape != target.shape:
        raise ValueError(f"Source and target must have the same shape, got {source.shape} and {target.shape}")

    # 統一シグネチャ: 本戦略では未使用
    del geom_dict, spectral_weights, n_eigenfunctions, secondary_iters
    del weight_type, eps, tau_temperature

    matchings, _slice_costs, ambient_costs = _compute_great_circle_min_candidates(
        source, target, key, iter_budget,
    )

    # ambient空間コスト最小の方向を選択
    best_idx = jnp.argmin(ambient_costs)
    return matchings[best_idx].astype(jnp.int32)
