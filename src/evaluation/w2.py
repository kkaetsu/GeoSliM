"""W2距離計算.

測地線距離ベースのW2距離を提供する。
- compute_geodesic_hungarian_w2: 測地線距離 + Hungarian法による厳密W2距離（デフォルト）
- compute_geodesic_sinkhorn_divergence: 測地線距離 + Sinkhorn divergence（参考用に残存）
- build_geodesic_cost_matrix: 重心座標補間による N×M 測地線コスト行列構築
- compute_w2_distance: スペクトル距離ベースのSinkhorn divergence（参考用に残存）
"""

from functools import partial
from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
from ott.geometry import geometry
from ott.tools import sliced
from ott.tools import sinkhorn_divergence as sd

from core.geodesics import compute_pairwise_spectral_distance_squared
from core.projection import projx


@partial(jax.jit, static_argnames=["metric_type", "precision_mode"])
def compute_w2_distance(
    samples1: jnp.ndarray,
    samples2: jnp.ndarray,
    geom_dict: Dict[str, Any],
    metric_type: str = "biharmonic",
    precision_mode: str = "standard",
) -> jnp.ndarray:
    """メッシュスペクトル測地距離を使ったSinkhorn divergence計算（JIT化）。

    ott.tools.sinkhorn_divergence.sinkhorn_divergenceを使用してW2距離を近似する。
    正則化バイアスを補正するため、同一分布の場合にdivergence≈0となる。

    数式: SD(x,y) = OT(x,y) - 0.5*OT(x,x) - 0.5*OT(y,y)

    Args:
        samples1: 点群1 (n, 3)
        samples2: 点群2 (m, 3)
        geom_dict: 幾何情報辞書（JIT互換、eigenvalues, eigenvectors等を含む）
            - geom_dictはPyTreeとして動的に渡す（static化しない）
        metric_type: 距離タイプ ("biharmonic" | "diffusion" | "commutetime" | "heat")
            - static引数：コンパイル時に分岐が確定
        precision_mode: 精度モード ("standard" | "high" | "ultra")
            - static引数：コンパイル時に設定が確定

    Returns:
        Sinkhorn divergenceの平方根（W2距離の近似）

    Note:
        - JIT化済み。metric_type, precision_modeはstatic引数として扱われる。
        - ott.tools.sinkhorn_divergenceを使用（3つのコスト行列をタプルで渡す）
        - NaN/Infチェックは行わない（JIT互換性のため、条件F準拠）。
    """
    # precision_modeから設定を取得（static引数なのでif分岐OK）
    if precision_mode == "standard":
        epsilon = 0.01
        max_iterations = 500
        threshold = 1e-3
    elif precision_mode == "high":
        epsilon = 0.005
        max_iterations = 1000
        threshold = 1e-4
    elif precision_mode == "ultra":
        epsilon = 0.001
        max_iterations = 2000
        threshold = 1e-5
    else:
        raise ValueError(f"Invalid precision_mode: {precision_mode}")

    # 3つのコスト行列を計算（x-y, x-x, y-y）
    cost_xy = compute_pairwise_spectral_distance_squared(
        geom_dict, samples1, samples2, metric_type=metric_type
    )
    cost_xx = compute_pairwise_spectral_distance_squared(
        geom_dict, samples1, samples1, metric_type=metric_type
    )
    cost_yy = compute_pairwise_spectral_distance_squared(
        geom_dict, samples2, samples2, metric_type=metric_type
    )

    # ott.tools.sinkhorn_divergence.sinkhorn_divergenceを使用
    # Geometry.prepare_divergencesは cost_matrix=(cost_xy, cost_xx, cost_yy) を受け取る
    divergence, _ = sd.sinkhorn_divergence(
        geometry.Geometry,
        cost_matrix=(cost_xy, cost_xx, cost_yy),
        epsilon=epsilon,
        solve_kwargs={
            "max_iterations": max_iterations,
            "threshold": threshold,
            "lse_mode": True,
        },
    )

    # 数値誤差で負になる場合があるため、0でクリップ
    return jnp.sqrt(jnp.maximum(divergence, 0.0))


def _get_sinkhorn_params(precision_mode: str):
    """precision_modeからSinkhornパラメータを取得する（共通ヘルパー）。

    Args:
        precision_mode: "standard" | "high" | "ultra"

    Returns:
        (epsilon, max_iterations, threshold)
    """
    if precision_mode == "standard":
        return 0.01, 500, 1e-3
    elif precision_mode == "high":
        return 0.005, 1000, 1e-4
    elif precision_mode == "ultra":
        return 0.001, 2000, 1e-5
    else:
        raise ValueError(f"Invalid precision_mode: {precision_mode}")


# =============================================================================
# 測地線距離ベース Sinkhorn divergence
# =============================================================================


@jax.jit
def build_geodesic_cost_matrix(
    geodesic_matrix: jnp.ndarray,
    face_idx_1: jnp.ndarray,
    bary_1: jnp.ndarray,
    face_idx_2: jnp.ndarray,
    bary_2: jnp.ndarray,
    faces: jnp.ndarray,
) -> jnp.ndarray:
    """重心座標補間による N×M 測地線コスト行列（二乗距離）を構築。

    サンプル p が面 f_p 上、重心座標 (b0, b1, b2)、面の頂点が (v0, v1, v2) のとき:
      d(p, q)^2 ≈ sum_i sum_j b_pi * b_qj * geo_matrix[v_pi, v_qj]^2

    9回のルックアップ/ペアで計算。fancy indexing で中間(N,V)配列を回避。

    Args:
        geodesic_matrix: (V, V) 頂点間測地線距離行列
        face_idx_1: (N,) サンプル1の面インデックス
        bary_1: (N, 3) サンプル1の重心座標
        face_idx_2: (M,) サンプル2の面インデックス
        bary_2: (M, 3) サンプル2の重心座標
        faces: (F, 3) 面-頂点インデックス

    Returns:
        (N, M) 測地線距離の二乗コスト行列
    """
    # 各サンプルが所属する面の頂点インデックスを取得
    v1 = faces[face_idx_1]  # (N, 3) - 頂点インデックス
    v2 = faces[face_idx_2]  # (M, 3) - 頂点インデックス

    # 9回のルックアップで重心座標補間
    cost = jnp.zeros((face_idx_1.shape[0], face_idx_2.shape[0]), dtype=geodesic_matrix.dtype)
    for i in range(3):
        for j in range(3):
            # fancy indexing: geodesic_matrix[v1[:, i, None], v2[None, :, j]] → (N, M)
            d_ij_sq = geodesic_matrix[v1[:, i, None], v2[None, :, j]] ** 2
            cost = cost + bary_1[:, i:i+1] * bary_2[None, :, j] * d_ij_sq

    return cost


def compute_geodesic_hungarian_w2(
    samples1: jnp.ndarray,
    samples2: jnp.ndarray,
    geodesic_matrix: jnp.ndarray,
    geom_dict: Dict[str, Any],
) -> float:
    """測地線距離 + Hungarian法による厳密W2距離。

    projxで面上の点のface_idx/bary_coordsを取得し、
    build_geodesic_cost_matrixでN×Nコスト行列を構築、
    scipy.optimize.linear_sum_assignmentで最適輸送を解く。

    Args:
        samples1: 生成サンプル (N, 3) -- JAX array
        samples2: ターゲットサンプル (N, 3) -- JAX array
        geodesic_matrix: V×V測地線距離行列 -- JAX array (V, V)
        geom_dict: 幾何辞書（projxに必要）

    Returns:
        W2距離（スカラー float）
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    faces = geom_dict["faces"]

    # projxでサンプルの面インデックスと重心座標を取得
    proj1 = projx(geom_dict, samples1)
    fi1 = proj1["face_idx"]
    b1 = proj1["bary_coords"]

    proj2 = projx(geom_dict, samples2)
    fi2 = proj2["face_idx"]
    b2 = proj2["bary_coords"]

    # N×Nコスト行列を構築（二乗測地線距離）
    cost_matrix = build_geodesic_cost_matrix(
        geodesic_matrix, fi1, b1, fi2, b2, faces
    )

    # numpy変換（Hungarianはscipy）
    cost_np = np.asarray(cost_matrix)

    # Hungarian割当
    row_ind, col_ind = linear_sum_assignment(cost_np)

    # W2 = sqrt(mean(cost[matched]))
    w2 = float(np.sqrt(np.mean(cost_np[row_ind, col_ind])))
    return w2


def _compute_empirical_hungarian_w2(cost_matrix: jnp.ndarray) -> float:
    """一様重み付き経験分布の exact W2 を Hungarian で解く.

    Args:
        cost_matrix: (N, N) ground cost squared

    Returns:
        sqrt(mean(optimal matched cost))
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    cost_np = np.asarray(cost_matrix)
    row_ind, col_ind = linear_sum_assignment(cost_np)
    return float(np.sqrt(np.mean(cost_np[row_ind, col_ind])))


@partial(jax.jit, static_argnums=(2,))
def _build_pairwise_cost_matrix(samples1: jnp.ndarray, samples2: jnp.ndarray, dist_fn) -> jnp.ndarray:
    """任意の測地線距離関数から N×N の二乗コスト行列を構築する."""
    return jax.vmap(
        lambda x: jax.vmap(lambda y: dist_fn(x, y) ** 2)(samples2)
    )(samples1)


@partial(jax.jit, static_argnames=["precision_mode"])
def compute_geodesic_sinkhorn_divergence(
    samples1: jnp.ndarray,
    samples2: jnp.ndarray,
    geodesic_matrix: jnp.ndarray,
    geom_dict: Dict[str, Any],
    precision_mode: str = "standard",
) -> jnp.ndarray:
    """測地線距離ベースのSinkhorn divergence（W2近似）。

    igl.exact_geodesicで前計算した V×V 測地線距離行列を使用し、
    projxで得た面インデックス・重心座標で N×M コスト行列を構築してから
    Sinkhorn divergenceを計算する。

    数式: SD(x,y) = OT(x,y) - 0.5*OT(x,x) - 0.5*OT(y,y)

    Args:
        samples1: 点群1 (N, 3)
        samples2: 点群2 (M, 3)
        geodesic_matrix: (V, V) 頂点間測地線距離行列（float32）
        geom_dict: 幾何情報辞書（projxに必要）
        precision_mode: 精度モード ("standard" | "high" | "ultra")

    Returns:
        Sinkhorn divergenceの平方根（W2距離の近似、スカラー）
    """
    epsilon, max_iterations, threshold = _get_sinkhorn_params(precision_mode)

    faces = geom_dict["faces"]

    # projxでサンプルの面インデックスと重心座標を取得
    proj1 = projx(geom_dict, samples1)
    fi1 = proj1["face_idx"]
    b1 = proj1["bary_coords"]

    proj2 = projx(geom_dict, samples2)
    fi2 = proj2["face_idx"]
    b2 = proj2["bary_coords"]

    # 3つのコスト行列を構築（x-y, x-x, y-y）
    cost_xy = build_geodesic_cost_matrix(geodesic_matrix, fi1, b1, fi2, b2, faces)
    cost_xx = build_geodesic_cost_matrix(geodesic_matrix, fi1, b1, fi1, b1, faces)
    cost_yy = build_geodesic_cost_matrix(geodesic_matrix, fi2, b2, fi2, b2, faces)

    # Sinkhorn divergence計算
    divergence, _ = sd.sinkhorn_divergence(
        geometry.Geometry,
        cost_matrix=(cost_xy, cost_xx, cost_yy),
        epsilon=epsilon,
        solve_kwargs={
            "max_iterations": max_iterations,
            "threshold": threshold,
            "lse_mode": True,
        },
    )

    return jnp.sqrt(jnp.maximum(divergence, 0.0))


# =============================================================================
# Sliced Wasserstein（スクリプト用、主パイプラインでは未使用）
# =============================================================================


@partial(jax.jit, static_argnames=["num_projections"])
def compute_sw2_distance(
    samples1: jnp.ndarray,
    samples2: jnp.ndarray,
    key: jax.Array,
    num_projections: int = 100,
) -> jnp.ndarray:
    """スライスワッサースタイン距離を計算（JIT化、ott-jax sliced_wasserstein使用）。

    ユークリッド空間のSW2距離。主パイプラインでは測地線Sinkhorn divergenceに
    置き換え済み。プロファイリングスクリプト等で引き続き使用。

    Args:
        samples1: 点群1 (n, d)
        samples2: 点群2 (n, d)
        key: JAX PRNGキー（射影ベクトル生成用）
        num_projections: 射影数（デフォルト: 100）、static引数

    Returns:
        SW2距離（スカラー）
    """
    sw_dist, _ = sliced.sliced_wasserstein(
        samples1,
        samples2,
        n_proj=num_projections,
        rng=key,
    )
    return sw_dist


# =============================================================================
# S^2 / T^d W2距離（非メッシュ）
# =============================================================================


def compute_w2_sphere(
    samples1: jnp.ndarray,
    samples2: jnp.ndarray,
    max_samples: Optional[int] = None,
) -> float:
    """S^{d-1} exact empirical W2（arccos測地線距離 + Hungarian）。

    各点の重みを 1/N とする経験分布同士の W2 を、球面測地線距離の二乗を
    ground cost とした assignment problem に落として厳密に解く。

    これまでは Sinkhorn divergence 近似を使っていたが、sphere/torus 実験では
    validation/test split が通常 2000 点であり、Hungarian の exact empirical W2
    のほうが意味が明確で、実測でも十分実用的だったため全評価をこちらに統一する。

    Args:
        samples1: S^{d-1}上の点群1 (N, D)
        samples2: S^{d-1}上の点群2 (M, D)
        max_samples: デバッグ用途の上限制限。None なら全点を使用する。

    Returns:
        exact empirical W2（スカラー）
    """
    from core.manifolds.sphere import dist as sphere_dist

    if max_samples is not None:
        if samples1.shape[0] > max_samples:
            samples1 = samples1[:max_samples]
        if samples2.shape[0] > max_samples:
            samples2 = samples2[:max_samples]

    if samples1.shape[0] != samples2.shape[0]:
        raise ValueError(
            "Exact Hungarian W2 requires equal sample counts, "
            f"got {samples1.shape[0]} and {samples2.shape[0]}"
        )

    cost_xy = _build_pairwise_cost_matrix(samples1, samples2, sphere_dist)
    return _compute_empirical_hungarian_w2(cost_xy)


def compute_w2_torus(
    samples1: jnp.ndarray,
    samples2: jnp.ndarray,
    max_samples: Optional[int] = None,
) -> float:
    """T^d exact empirical W2（periodic測地線距離 + Hungarian）。

    flat torus 上でも各点を一様重み 1/N の経験分布と見なすと、W2 は shortest-path
    geodesic cost の assignment problem に落ちるため Hungarian で厳密に計算できる。

    Args:
        samples1: T^d上の点群1 (N, d), 値域 [0, 2*pi)
        samples2: T^d上の点群2 (M, d), 値域 [0, 2*pi)
        max_samples: デバッグ用途の上限制限。None なら全点を使用する。

    Returns:
        exact empirical W2（スカラー）
    """
    from core.manifolds.flat_torus import pairwise_squared_geodesic_cost_matrix

    if max_samples is not None:
        if samples1.shape[0] > max_samples:
            samples1 = samples1[:max_samples]
        if samples2.shape[0] > max_samples:
            samples2 = samples2[:max_samples]

    if samples1.shape[0] != samples2.shape[0]:
        raise ValueError(
            "Exact Hungarian W2 requires equal sample counts, "
            f"got {samples1.shape[0]} and {samples2.shape[0]}"
        )

    cost_xy = pairwise_squared_geodesic_cost_matrix(samples1, samples2)
    return _compute_empirical_hungarian_w2(cost_xy)
