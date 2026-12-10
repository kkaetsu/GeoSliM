"""ODE求解・速度場モジュール

FMOGG (Flow Matching on General Geometries) 準拠のスペクトル測地線計算。
ODE積分は明示Euler法（FMOGG solvers.py準拠: x_{n+1} = x_n + dt * v_n）。

主要API:
- solve_path_batch: バッチODE積分（本番使用）
- compute_geodesic_matrix_cached: V×V測地線距離行列（ディスクキャッシュ付き）
- compute_geodesic_matrix: V×V測地線距離行列（キャッシュなし）
- compute_pairwise_spectral_distance_squared: pairwise距離行列（W2計算用）
- spectral_distance_squared: スペクトル距離の2乗（biharmonic/diffusion/commutetime/heat）
- spectral_distance_coords: 3D座標からスペクトル距離を計算
- velocity_field: FMOGG速度場（バッチ専用）
- solve_path_at_times: ODE積分（明示Euler法、不均一時刻配列対応）
- solve_path: 等間隔ODE積分（solve_path_at_timesに委譲）
- inner: リーマン内積

数式（FMOGG準拠）:
- 速度場: u_t(x|x1) = -d(x0,x1) * ∇d(x,x1) / ||∇d||²
- biharmonic距離: d² = Σ (φ_x - φ_y)² / λ²
- diffusion距離: d² = Σ exp(-2τλ) * (φ_x - φ_y)²
- commutetime距離: d² = Σ (φ_x - φ_y)² / λ
- heat距離: d² = -4τ * log(Σ exp(-τλ) * φ_x * φ_y)

注意:
- heat距離でk <= 0の場合、NaN/Infを返す（サニタイズしない）
- 呼び出し側で入力の妥当性を検証すること
"""

import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
from core.interpolation import interpolate_eigenfunctions, interpolate_eigenfunctions_barycentric
from core.projection import projx, projx_local, _project_to_face
from core.constants import (
    SPECTRAL_DISTANCE_EPS,
    GRADIENT_NORM_EPS,
    DIFFUSION_TIME_TAU,
)

_logger = logging.getLogger(__name__)


# =============================================================================
# 距離勾配関数（JIT外で定義してtracer leak回避）
# =============================================================================


def _biharmonic_distance_from_phi(
    phi_x: jnp.ndarray,
    phi_x1: jnp.ndarray,
    eigenvalues: jnp.ndarray,
) -> jnp.ndarray:
    """固有関数値からbiharmonic距離を計算（勾配関数の共通カーネル）

    d(x, x1) = sqrt(Σ (φ(x) - φ(x1))² / λ² + eps)

    jax.grad対象関数の内部で呼ばれるため、JIT化しない。

    Args:
        phi_x: 現在位置の固有関数値 (K,)
        phi_x1: 終点の固有関数値 (K,)
        eigenvalues: 固有値 (K,)

    Returns:
        距離スカラー
    """
    weighted_diff = (phi_x - phi_x1) / eigenvalues
    dist_sq = jnp.sum(weighted_diff ** 2)
    return jnp.sqrt(dist_sq + SPECTRAL_DISTANCE_EPS)


def _single_distance_for_grad(
    geom_dict, x_single: jnp.ndarray, x1_single: jnp.ndarray
) -> jnp.ndarray:
    """単点間のスペクトル距離（勾配計算用）

    velocity_fieldで使用するjax.gradの対象関数。
    JIT外で定義することでretracing問題を回避。

    Args:
        geom_dict: 幾何情報辞書
        x_single: 現在位置 (3,)
        x1_single: 終点 (3,)

    Returns:
        距離スカラー
    """
    phi_x = interpolate_eigenfunctions(geom_dict, x_single[None, :], use_barycentric=True)[0]
    phi_x1 = interpolate_eigenfunctions(geom_dict, x1_single[None, :], use_barycentric=True)[0]
    return _biharmonic_distance_from_phi(phi_x, phi_x1, geom_dict["eigenvalues"])


# argnums=1: x_single（第2引数）に対する勾配を計算
_grad_single_distance = jax.grad(_single_distance_for_grad, argnums=1)


def _single_distance_for_grad_cached(
    geom_dict, x_single: jnp.ndarray, phi_x1_cached: jnp.ndarray
) -> jnp.ndarray:
    """単点間のスペクトル距離（phi_x1事前計算版）

    solve_path_at_times内でx1の固有関数補間を毎ステップ再計算する
    冗長性を排除した最適化版。_single_distance_for_gradと数学的に同値。

    Args:
        geom_dict: 幾何情報辞書
        x_single: 現在位置 (3,)
        phi_x1_cached: 終点の固有関数値 (K,)（事前計算済み）

    Returns:
        距離スカラー
    """
    phi_x = interpolate_eigenfunctions(geom_dict, x_single[None, :], use_barycentric=True)[0]
    return _biharmonic_distance_from_phi(phi_x, phi_x1_cached, geom_dict["eigenvalues"])


# argnums=1: x_single（第2引数）に対する勾配を計算
_grad_single_distance_cached = jax.grad(
    _single_distance_for_grad_cached, argnums=1
)


def _single_distance_for_grad_face_cached(
    geom_dict, x_single: jnp.ndarray, phi_x1_cached: jnp.ndarray,
    face_idx_cached: jnp.ndarray,
) -> jnp.ndarray:
    """単点間のスペクトル距離（face_idx事前計算版）

    projx内のO(F)全面探索を排除し、キャッシュ済みface_idxから
    直接barycentric座標を計算する。
    argminの勾配はゼロのため、数学的に_single_distance_for_grad_cachedと同値。

    Args:
        geom_dict: 幾何情報辞書
        x_single: 現在位置 (3,)
        phi_x1_cached: 終点の固有関数値 (K,)（事前計算済み）
        face_idx_cached: キャッシュ済み面インデックス (JAX scalar int)
            projx()['face_idx'][0]の返り値をそのまま使用する。

    Returns:
        距離スカラー
    """
    bary_coords, _ = _project_to_face(
        geom_dict, x_single[None, :], face_idx_cached[None]
    )
    phi_x = interpolate_eigenfunctions_barycentric(
        geom_dict, face_idx_cached[None], bary_coords
    )[0]
    return _biharmonic_distance_from_phi(phi_x, phi_x1_cached, geom_dict["eigenvalues"])


# argnums=1: x_single（第2引数）に対する勾配を計算
_grad_single_distance_face_cached = jax.grad(
    _single_distance_for_grad_face_cached, argnums=1
)


@partial(jax.jit, static_argnames=["distance_type"])
def _compute_spectral_distance_from_phi(geom_dict,
    phi_x: jnp.ndarray,
    phi_y: jnp.ndarray,
    distance_type: str = "biharmonic"
) -> jnp.ndarray:
    """固有関数値からスペクトル距離を計算（内部関数）"""
    diff = phi_x - phi_y
    eigenvalues = geom_dict["eigenvalues"]
    if distance_type == "biharmonic":
        weighted_diff = diff / eigenvalues
        dist_sq = jnp.sum(weighted_diff ** 2, axis=-1)
    elif distance_type == "diffusion":
        tau = DIFFUSION_TIME_TAU
        lam_min = jnp.min(geom_dict["eigenvalues"])
        weights = jnp.exp(-2 * tau * (geom_dict["eigenvalues"] - lam_min))
        dist_sq = jnp.sum(weights * (diff ** 2), axis=-1)
    else:
        raise ValueError(f"Unknown distance_type: {distance_type}")
    return jnp.sqrt(dist_sq + SPECTRAL_DISTANCE_EPS)


@partial(jax.jit, static_argnames=["distance_type", "differentiable"])
def spectral_distance_coords(geom_dict,
    x: jnp.ndarray,
    y: jnp.ndarray,
    distance_type: str = "biharmonic",
    differentiable: bool = True
) -> jnp.ndarray:
    """3D座標からスペクトル距離を計算（バッチ専用、JIT化）

    Args:
        geom_dict: 幾何情報辞書（JIT互換）
            - geom_dictはPyTreeとして動的に渡す
        x: 点1の座標 (B, 3) - バッチ専用
        y: 点2の座標 (B, 3) - バッチ専用
        distance_type: 距離タイプ ("biharmonic" | "diffusion")
            - static引数：コンパイル時に分岐が確定
        differentiable: 微分可能な補間を使用するか
            - static引数：コンパイル時に分岐が確定

    Returns:
        距離 (B,)
    """
    phi_x = interpolate_eigenfunctions(geom_dict, x, use_barycentric=differentiable)
    phi_y = interpolate_eigenfunctions(geom_dict, y, use_barycentric=differentiable)
    return _compute_spectral_distance_from_phi(geom_dict, phi_x, phi_y, distance_type=distance_type)


@partial(jax.jit, static_argnames=["metric_type", "debug"])
def spectral_distance_squared(geom_dict,
    x: jnp.ndarray,
    y: jnp.ndarray,
    metric_type: str = "biharmonic",
    debug: bool = False
) -> jnp.ndarray:
    """スペクトル距離の2乗（バッチ専用、JIT化）

    Args:
        geom_dict: 幾何情報辞書（JIT互換、metric_typeは含まない）
        x: 点1の座標 (B, 3) - バッチ専用
        y: 点2の座標 (B, 3) - バッチ専用
        metric_type: 距離タイプ ("biharmonic" | "diffusion" | "commutetime" | "heat")
            static引数（tracer leak回避のため）
        debug: Trueの場合、中間値をログ出力
            static引数（tracer leak回避のため）

    Returns:
        距離の2乗 (B,)

    Notes:
        metric_type="heat"の場合、FMOGG準拠の数式を使用:
          k = Σ exp(-τ*λ_i) * φ_i(x) * φ_i(y)
          d² = -4τ * log(k)

        k <= 0 の場合、log(k)はNaN/Infを返す（サニタイズしない）。
    """
    phi_x = interpolate_eigenfunctions(geom_dict, x, use_barycentric=True)
    phi_y = interpolate_eigenfunctions(geom_dict, y, use_barycentric=True)
    diff = phi_x - phi_y
    eigenvalues = geom_dict["eigenvalues"]

    if metric_type == "biharmonic":
        weighted_diff = diff / eigenvalues
        dist_sq = jnp.sum(weighted_diff ** 2, axis=-1)
    elif metric_type == "diffusion":
        tau = DIFFUSION_TIME_TAU
        lam_min = jnp.min(eigenvalues)
        weights = jnp.exp(-2 * tau * (eigenvalues - lam_min))
        dist_sq = jnp.sum(weights * (diff ** 2), axis=-1)
    elif metric_type == "commutetime":
        dist_sq = jnp.sum((diff ** 2) / eigenvalues, axis=-1)
    elif metric_type == "heat":
        # FMOGG mesh.py L137-142準拠:
        #   k = Σ exp(-τ*λ_i) * φ_i(x) * φ_i(y)
        #   d² = -4τ * log(k)
        # 注意: k <= 0 の場合、log(k)はNaN/Infを返す（サニタイズしない）
        tau = DIFFUSION_TIME_TAU
        weights = jnp.exp(-tau * geom_dict["eigenvalues"])
        k = jnp.sum(weights * phi_x * phi_y, axis=-1)
        if debug:
            jax.debug.print("heat distance k value: {}", k)
        dist_sq = -4 * tau * jnp.log(k)
    else:
        raise ValueError(f"Unknown metric_type: {metric_type}")

    return dist_sq


@jax.jit
def velocity_field(geom_dict,
    x: jnp.ndarray,
    x0: jnp.ndarray,
    x1: jnp.ndarray
) -> jnp.ndarray:
    """FMOGG準拠の速度場を計算（バッチ専用、JIT化）

    数式: u_t(x|x1) = -d(x0,x1) * ∇d(x,x1) / ||∇d||²

    Args:
        geom_dict: 幾何情報辞書（JIT互換）
        x: 現在位置 (B, 3) - バッチ専用
        x0: 始点 (B, 3) - バッチ専用
        x1: 終点 (B, 3) - バッチ専用

    Returns:
        velocity: 速度ベクトル (B, 3)
    """
    # 始点-終点間の距離を計算
    d_x0_x1 = spectral_distance_coords(geom_dict, x0, x1)

    # 勾配計算: モジュールレベルで定義した_grad_single_distanceを使用
    # vmapでバッチ全体に適用（geom_dictは共有、x/x1はバッチ次元でマップ）
    grad_d = jax.vmap(
        lambda x_i, x1_i: _grad_single_distance(geom_dict, x_i, x1_i),
        in_axes=(0, 0)
    )(x, x1)

    # 速度場の計算: u = -d(x0,x1) * ∇d / ||∇d||²
    grad_norm_sq = jnp.sum(grad_d ** 2, axis=-1) + GRADIENT_NORM_EPS
    velocities = -d_x0_x1[:, None] * grad_d / grad_norm_sq[:, None]
    return velocities


@jax.jit
def inner(geom_dict,
    x: jnp.ndarray,
    v1: jnp.ndarray,
    v2: jnp.ndarray
) -> jnp.ndarray:
    """リーマン内積（バッチ専用、JIT化）

    Args:
        geom_dict: 幾何情報辞書（JIT互換）
        x: 点 (B, 3) - バッチ専用
        v1: ベクトル1 (B, 3)
        v2: ベクトル2 (B, 3)

    Returns:
        inner: 内積 (B,)
    """
    def single_inner(x_single, v1_single, v2_single):
        dists = jnp.linalg.norm(x_single - geom_dict["vertices"], axis=-1)
        nearest_idx = jnp.argmin(dists)
        mass = geom_dict["mass_diag"][nearest_idx]
        return jnp.sum(v1_single * v2_single) * mass

    return jax.vmap(single_inner)(x, v1, v2)


@partial(jax.jit, static_argnames=["n_steps", "projx_flag"])
def solve_path(geom_dict,
    x0: jnp.ndarray,
    x1: jnp.ndarray,
    t_final: float,
    n_steps: int,
    projx_flag: bool = True
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """等間隔のパス積分（solve_path_at_timesに委譲）

    Args:
        geom_dict: 幾何情報辞書（JIT互換）
        x0: 始点 (3,)
        x1: 終点 (3,)
        t_final: 最終時刻（0 < t_final <= 1 を想定、呼び出し側で保証）
        n_steps: 返り点数（>= 2推奨）
        projx_flag: メッシュ表面に射影するか

    Returns:
        trajectory: 軌跡 (n_steps, 3)
        velocities: 速度場 (n_steps, 3)
    """
    t_array = jnp.linspace(0.0, t_final, n_steps)
    return solve_path_at_times(geom_dict, x0, x1, t_array, projx_flag)


@partial(jax.jit, static_argnames=["projx_flag"])
def solve_path_at_times(
    geom_dict: Dict[str, Any],
    x0: jnp.ndarray,
    x1: jnp.ndarray,
    t_array: jnp.ndarray,
    projx_flag: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """FMOGG準拠: 指定した時間配列でパス計算（明示Euler法、JIT化）

    不均一時間配列（ノイズ入りグリッド）に対応。
    FMOGG solvers.py euler_step準拠: x_{n+1} = x_n + dt * v_n

    face_idxキャッシュ最適化:
    projx_flag=True時、前ステップのprojxで得たface_idxを
    次ステップの勾配計算で再利用し、冗長なO(F)全面探索を排除。
    argminの勾配はゼロのため、数学的に同値。

    Args:
        geom_dict: メッシュ幾何情報（JIT互換）
        x0: 始点 (3,)
        x1: 終点 (3,)
        t_array: 時刻配列 (T,) - 不均一対応、[0, t1, t2, ..., t_final]
        projx_flag: メッシュ射影を適用するか

    Returns:
        x_t: (T, 3) - 各時刻での位置
        u_t: (T, 3) - 各時刻での速度
    """
    # --- 定数の事前計算 ---
    # phi_x1: 終点の固有関数値（use_barycentric=True → 内部でprojxを呼ぶ）
    phi_x1 = interpolate_eigenfunctions(
        geom_dict, x1[None, :], use_barycentric=True
    )[0]  # (K,)

    dt_array = t_array[1:] - t_array[:-1]

    # projx_flagはstatic引数のため、if分岐はコンパイル時に確定
    if projx_flag:
        # phi_x0 + initial face_idxを同時取得（projx 1回で済ませる）
        proj_result_x0 = projx(geom_dict, x0[None, :])
        phi_x0 = interpolate_eigenfunctions_barycentric(
            geom_dict, proj_result_x0['face_idx'], proj_result_x0['bary_coords']
        )[0]  # (K,)
        initial_face_idx = proj_result_x0['face_idx'][0]

        d_x0_x1 = _biharmonic_distance_from_phi(
            phi_x0, phi_x1, geom_dict["eigenvalues"]
        )

        # face_idxキャッシュ版: carryに(x, face_idx)を含める
        def _compute_velocity_with_face(x, face_idx):
            grad_d = _grad_single_distance_face_cached(
                geom_dict, x, phi_x1, face_idx
            )
            grad_norm_sq = jnp.sum(grad_d ** 2) + GRADIENT_NORM_EPS
            return -d_x0_x1 * grad_d / grad_norm_sq

        face_neighbors = geom_dict['face_neighbors']

        def euler_step(carry, dt):
            x, face_idx = carry
            v = _compute_velocity_with_face(x, face_idx)
            x_next = x + dt * v
            # 局所探索: 前ステップのface_idxの隣接面のみ探索
            proj_result = projx_local(
                geom_dict, x_next[None, :], face_idx[None], face_neighbors
            )
            x_next = proj_result['projected_points'][0]
            new_face_idx = proj_result['face_idx'][0]
            return (x_next, new_face_idx), (x, v)

        (x_final, _final_face_idx), (xs, vs) = jax.lax.scan(
            euler_step, (x0, initial_face_idx), dt_array
        )
        v_final = _compute_velocity_with_face(x_final, _final_face_idx)
    else:
        # projx_flag=Falseの場合: face_idxキャッシュ不要
        phi_x0 = interpolate_eigenfunctions(
            geom_dict, x0[None, :], use_barycentric=True
        )[0]  # (K,)

        d_x0_x1 = _biharmonic_distance_from_phi(
            phi_x0, phi_x1, geom_dict["eigenvalues"]
        )

        def _compute_velocity(x):
            grad_d = _grad_single_distance_cached(geom_dict, x, phi_x1)
            grad_norm_sq = jnp.sum(grad_d ** 2) + GRADIENT_NORM_EPS
            return -d_x0_x1 * grad_d / grad_norm_sq

        def euler_step(x, dt):
            v = _compute_velocity(x)
            x_next = x + dt * v
            return x_next, (x, v)

        x_final, (xs, vs) = jax.lax.scan(euler_step, x0, dt_array)
        v_final = _compute_velocity(x_final)

    trajectory = jnp.concatenate([xs, x_final[None, :]], axis=0)
    velocities = jnp.concatenate([vs, v_final[None, :]], axis=0)
    return trajectory, velocities


@partial(jax.jit, static_argnames=["projx_flag"])
def solve_path_batch(
    geom_dict: Dict[str, Any],
    x0_batch: jnp.ndarray,
    x1_batch: jnp.ndarray,
    t_array: jnp.ndarray,
    projx_flag: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """FMOGG準拠: scan(vmap)構造のバッチODE積分

    各タイムステップでN個全ペアを同時処理。
    projxは(N,3)バッチで1回/ステップ呼び出し（旧: (1,3)をN×T回）。

    Args:
        geom_dict: メッシュ幾何情報
        x0_batch: 始点バッチ (N, 3)
        x1_batch: 終点バッチ (N, 3)
        t_array: 時刻配列 (T,)
        projx_flag: メッシュ射影適用

    Returns:
        x_t: (T, N, 3) - 各時刻での位置
        u_t: (T, N, 3) - 各時刻での速度
        face_idx_t: (T, N) - 各時刻での面インデックス（projx_flag=Falseなら-1）
    """
    eigenvalues = geom_dict["eigenvalues"]
    dt_array = t_array[1:] - t_array[:-1]  # (T-1,)

    # 全ペアの終点固有関数を事前計算
    phi_x1_batch = interpolate_eigenfunctions(
        geom_dict, x1_batch, use_barycentric=True
    )  # (N, K)

    if projx_flag:
        # 始点を射影し、phi_x0 と face_idx を同時取得
        proj_result_x0 = projx(geom_dict, x0_batch)  # バッチ (N, 3)
        phi_x0_batch = interpolate_eigenfunctions_barycentric(
            geom_dict, proj_result_x0['face_idx'], proj_result_x0['bary_coords']
        )  # (N, K)
        initial_face_idx = proj_result_x0['face_idx']  # (N,)

        # 始点-終点間距離（全ペア）
        d_batch = jax.vmap(
            lambda p0, p1: _biharmonic_distance_from_phi(p0, p1, eigenvalues)
        )(phi_x0_batch, phi_x1_batch)  # (N,)

        def _velocity_single_face(x, phi_x1, face_idx, d_x0_x1):
            grad_d = _grad_single_distance_face_cached(geom_dict, x, phi_x1, face_idx)
            grad_norm_sq = jnp.sum(grad_d ** 2) + GRADIENT_NORM_EPS
            return -d_x0_x1 * grad_d / grad_norm_sq

        velocity_batch_fn = jax.vmap(_velocity_single_face)
        face_neighbors = geom_dict['face_neighbors']

        def euler_step(carry, dt):
            x_batch, face_idx_batch = carry
            v_batch = velocity_batch_fn(x_batch, phi_x1_batch, face_idx_batch, d_batch)
            x_next = x_batch + dt * v_batch  # dtはスカラー → (N,3)にbroadcast
            # 局所探索: 前ステップのface_idx_batchの隣接面のみ探索
            proj_result = projx_local(
                geom_dict, x_next, face_idx_batch, face_neighbors
            )
            return (proj_result['projected_points'], proj_result['face_idx']), (x_batch, v_batch, face_idx_batch)

        (x_final, final_face_idx), (xs, vs, face_idxs) = jax.lax.scan(
            euler_step, (x0_batch, initial_face_idx), dt_array
        )
        v_final = velocity_batch_fn(x_final, phi_x1_batch, final_face_idx, d_batch)
    else:
        # projx_flag=False: 射影なし
        phi_x0_batch = interpolate_eigenfunctions(
            geom_dict, x0_batch, use_barycentric=True
        )  # (N, K)

        d_batch = jax.vmap(
            lambda p0, p1: _biharmonic_distance_from_phi(p0, p1, eigenvalues)
        )(phi_x0_batch, phi_x1_batch)  # (N,)

        def _velocity_single(x, phi_x1, d_x0_x1):
            grad_d = _grad_single_distance_cached(geom_dict, x, phi_x1)
            grad_norm_sq = jnp.sum(grad_d ** 2) + GRADIENT_NORM_EPS
            return -d_x0_x1 * grad_d / grad_norm_sq

        velocity_batch_fn_no_proj = jax.vmap(_velocity_single)

        def euler_step(x_batch, dt):
            v_batch = velocity_batch_fn_no_proj(x_batch, phi_x1_batch, d_batch)
            x_next = x_batch + dt * v_batch
            return x_next, (x_batch, v_batch)

        x_final, (xs, vs) = jax.lax.scan(euler_step, x0_batch, dt_array)
        v_final = velocity_batch_fn_no_proj(x_final, phi_x1_batch, d_batch)
        # projx_flag=Falseではface_idx不要: ダミー値(-1)で3-tuple統一
        face_idxs = None  # sentinel

    # xs: (T-1, N, 3), x_final: (N, 3) → (T, N, 3)
    trajectory = jnp.concatenate([xs, x_final[None, :, :]], axis=0)
    velocities = jnp.concatenate([vs, v_final[None, :, :]], axis=0)

    if face_idxs is not None:
        # projx_flag=True: scanから取得したface_idxを結合
        face_idx_trajectory = jnp.concatenate(
            [face_idxs, final_face_idx[None, :]], axis=0
        )
    else:
        # projx_flag=False: ダミー face_idx
        face_idx_trajectory = jnp.full(
            trajectory.shape[:2], -1, dtype=jnp.int32
        )
    return trajectory, velocities, face_idx_trajectory


@partial(jax.jit, static_argnames=["metric_type"])
def compute_pairwise_spectral_distance_squared(
    geom_dict: Dict[str, Any],
    samples1: jnp.ndarray,
    samples2: jnp.ndarray,
    metric_type: str = "biharmonic",
) -> jnp.ndarray:
    """メッシュスペクトル距離二乗のpairwise行列を計算する（JIT化）。

    W2計算用のコスト行列として使用。

    Args:
        geom_dict: 幾何情報辞書（JIT互換、eigenvalues, eigenvectors等を含む）
            - geom_dictはPyTreeとして動的に渡す（static化しない）
        samples1: 点群1 (n, 3)
        samples2: 点群2 (m, 3)
        metric_type: 距離タイプ ("biharmonic" | "diffusion" | "commutetime" | "heat")
            - static引数：コンパイル時に分岐が確定

    Returns:
        距離二乗行列 (n, m)

    Note:
        W2計算ではコスト行列として距離二乗を使うため、sqrtは不要。
    """
    def single_distance(x1, x2):
        return spectral_distance_squared(geom_dict, x1[None, :], x2[None, :], metric_type=metric_type)[0]

    def row_distances(x1):
        return jax.vmap(lambda x2: single_distance(x1, x2))(samples2)

    return jax.vmap(row_distances)(samples1)


# =============================================================================
# 測地線距離行列（igl.exact_geodesic）
# =============================================================================


def compute_geodesic_matrix(
    vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """V×V測地線距離行列を前計算（igl.exact_geodesic使用）。

    訓練開始時に1回だけ呼び出す。各頂点をソースとして全頂点への
    exact geodesic距離を計算する。

    Args:
        vertices: (V, 3) メッシュ頂点（float64に変換）
        faces: (F, 3) 面インデックス（int64に変換）

    Returns:
        (V, V) float64 対称行列（D[i,j] = 頂点i-j間の測地線距離）
    """
    import igl

    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    n_vertices = len(V)
    all_vt = np.arange(n_vertices, dtype=np.int64)

    _logger.info(
        "測地線距離行列計算開始: V=%d (推定サイズ: %.1f MB)",
        n_vertices, n_vertices**2 * 8 / 1024**2,
    )
    t_start = time.monotonic()
    next_log_pct = 10  # 次にログ出力する進捗率(%)

    D = np.zeros((n_vertices, n_vertices), dtype=np.float64)
    for src in range(n_vertices):
        D[src] = igl.exact_geodesic(
            V, F, VS=np.array([src], dtype=np.int64), VT=all_vt
        )
        pct = (src + 1) * 100 // n_vertices
        if pct >= next_log_pct:
            elapsed = time.monotonic() - t_start
            eta = elapsed / (src + 1) * (n_vertices - src - 1)
            _logger.info(
                "測地線距離行列計算中: %d%% (%d/%d), elapsed=%.1fs, ETA=%.1fs",
                pct, src + 1, n_vertices, elapsed, eta,
            )
            next_log_pct = pct + 10

    # 浮動小数点誤差吸収のため対称化
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)

    elapsed = time.monotonic() - t_start
    _logger.info("測地線距離行列計算完了: %.1fs", elapsed)
    return D


def compute_geodesic_matrix_cached(
    vertices: np.ndarray,
    faces: np.ndarray,
    cache_dir: Optional[str] = None,
) -> np.ndarray:
    """測地線距離行列を計算（ディスクキャッシュ付き）。

    cache_dir/geodesic_matrix_{hash}.npy にキャッシュ。
    ハッシュはメッシュの頂点・面データから計算する。

    Args:
        vertices: (V, 3) メッシュ頂点
        faces: (F, 3) 面インデックス
        cache_dir: キャッシュディレクトリのパス（Noneならキャッシュなし）

    Returns:
        (V, V) float64 対称行列
    """
    from filelock import FileLock

    if cache_dir is not None:
        cache_dir_path = Path(cache_dir)
        cache_dir_path.mkdir(parents=True, exist_ok=True)
        # メッシュの一意識別子（頂点+面データのMD5ハッシュ）
        key = hashlib.md5(
            np.asarray(vertices, dtype=np.float64).tobytes()
            + np.asarray(faces, dtype=np.int64).tobytes()
        ).hexdigest()[:12]
        cache_path = cache_dir_path / f"geodesic_matrix_{key}.npy"
        if cache_path.exists():
            _logger.info("測地線距離行列をキャッシュから読み込み: %s", cache_path)
            return np.load(cache_path)

    matrix = compute_geodesic_matrix(vertices, faces)

    if cache_dir is not None:
        lock = FileLock(cache_path.with_suffix(".lock"), timeout=120)
        with lock:
            # ロック取得後に再度チェック（race condition防止）
            if cache_path.exists():
                _logger.info("測地線距離行列をキャッシュから読み込み（ロック後）: %s", cache_path)
                return np.load(cache_path)
            np.save(cache_path, matrix)
            _logger.info(
                "測地線距離行列をキャッシュに保存: %s (%.1f MB)",
                cache_path, matrix.nbytes / 1024 / 1024,
            )

    return matrix
