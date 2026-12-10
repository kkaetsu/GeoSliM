"""メッシュ投影モジュール

3D点をメッシュ表面に投影する機能を提供。

主要API:
- projx: メッシュ表面への投影（全面探索・JIT化）
- projx_local: メッシュ表面への投影（隣接面探索・JIT化、temporal coherence用）
- proju: 接空間射影（法線成分を除去）

アルゴリズム（FMOGG準拠）:
1. 全面への射影距離を計算
2. 最近傍面を選択
3. 面上への平面射影
4. 三角形外の場合はエッジにクランプ
5. 重心座標を正規化
"""

from typing import Dict, Tuple
from functools import partial
import jax
import jax.numpy as jnp

from core.constants import (
    EDGE_LENGTH_THRESHOLD,
    NORMAL_NORM_EPS,
    BARYCENTRIC_DENOM_EPS,
)


def _select_by_index(projected: jnp.ndarray, face_idx: jnp.ndarray) -> jnp.ndarray:
    """各点について、face_idxで指定された射影結果を選択

    Args:
        projected: 全面への射影結果 (N, F, 3)
        face_idx: 選択する面インデックス (N,)

    Returns:
        選択された射影点 (N, 3)
    """
    return jax.vmap(lambda p, i: p[i])(projected, face_idx)


def _project_to_edge(
    p: jnp.ndarray,
    v0: jnp.ndarray,
    v1: jnp.ndarray
) -> jnp.ndarray:
    """点pを辺v0-v1に直交射影（FMOGG準拠）

    Args:
        p: 射影する点 (3,) または (B, 3)
        v0: 辺の始点 (3,) または (B, 3)
        v1: 辺の終点 (3,) または (B, 3)

    Returns:
        辺上の最近傍点 (3,) または (B, 3)
    """
    edge = v1 - v0
    edge_len_sq = jnp.sum(edge * edge, axis=-1, keepdims=True)
    safe_edge_len_sq = jnp.where(edge_len_sq > EDGE_LENGTH_THRESHOLD, edge_len_sq, 1.0)
    t = jnp.sum((p - v0) * edge, axis=-1, keepdims=True) / safe_edge_len_sq
    t = jnp.clip(t, 0.0, 1.0)
    t = jnp.where(edge_len_sq > EDGE_LENGTH_THRESHOLD, t, 0.0)
    return v0 + t * edge


def _project_point_to_triangle(
    point: jnp.ndarray,
    v0: jnp.ndarray,
    v1: jnp.ndarray,
    v2: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """点を三角形に投影し、重心座標・射影点・距離を返す

    Args:
        point: 射影する点 (3,)
        v0, v1, v2: 三角形の頂点 (3,)

    Returns:
        bary_coords: 重心座標 (3,) [lambda0, lambda1, lambda2]
        projected_point: 射影点 (3,)
        distance: 距離 ()
    """
    e0 = v1 - v0
    e1 = v2 - v0
    normal = jnp.cross(e0, e1)
    normal = normal / (jnp.linalg.norm(normal) + NORMAL_NORM_EPS)

    to_point = point - v0
    dist_to_plane = jnp.dot(to_point, normal)
    plane_proj = point - dist_to_plane * normal

    d00 = jnp.dot(e0, e0)
    d01 = jnp.dot(e0, e1)
    d11 = jnp.dot(e1, e1)
    v = plane_proj - v0
    d20 = jnp.dot(v, e0)
    d21 = jnp.dot(v, e1)

    # Cramer's ruleによる重心座標(λ1, λ2)の計算
    # 線形系: v = λ1*e0 + λ2*e1 を解く
    #
    # 行列形式: [e0|e1] * [λ1; λ2] = v
    # Cramer's rule: λ1 = det([v|e1]) / det([e0|e1])
    #                λ2 = det([e0|v]) / det([e0|e1])
    #
    # 2次元の場合、det([a|b]) = a_x*b_y - a_y*b_x
    # d00, d01, d11: 内積 (e0·e0, e0·e1, e1·e1)
    # d20, d21: 内積 (v·e0, v·e1)
    # denom = d00*d11 - d01*d01: Gram行列式
    denom = d00 * d11 - d01 * d01 + BARYCENTRIC_DENOM_EPS
    lambda1 = (d11 * d20 - d01 * d21) / denom
    lambda2 = (d00 * d21 - d01 * d20) / denom
    lambda0 = 1.0 - lambda1 - lambda2

    inside = (lambda0 >= 0) & (lambda1 >= 0) & (lambda2 >= 0)

    bary_raw = jnp.stack([lambda0, lambda1, lambda2])
    bary_clamped = jnp.clip(bary_raw, 0.0, 1.0)
    bary_normalized = bary_clamped / (jnp.sum(bary_clamped) + BARYCENTRIC_DENOM_EPS)

    proj_clamped = (
        bary_normalized[0] * v0 +
        bary_normalized[1] * v1 +
        bary_normalized[2] * v2
    )
    projected_point = jnp.where(inside, plane_proj, proj_clamped)
    distance = jnp.linalg.norm(point - projected_point)

    bary_final = jnp.where(inside, bary_raw, bary_normalized)

    return bary_final, projected_point, distance


def _project_single_point_to_face(
    point: jnp.ndarray,
    f_v0: jnp.ndarray,
    f_v1: jnp.ndarray,
    f_v2: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """単一の点を単一の面に射影（vmap用プリミティブ）

    Args:
        point: 射影する点 (3,)
        f_v0, f_v1, f_v2: 面の頂点 (3,)

    Returns:
        distance: 距離 ()
        projected: 射影点 (3,)
    """
    _, proj, dist = _project_point_to_triangle(point, f_v0, f_v1, f_v2)
    return dist, proj


@jax.jit
def _compute_dist_to_all_faces_jit(
    face_v0: jnp.ndarray,
    face_v1: jnp.ndarray,
    face_v2: jnp.ndarray,
    points: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """全面への射影距離を計算（JIT化版・GPU最適化）

    フラット化された二重vmapによりメモリ効率を改善:
    - 外側vmap: 点に対して (axis=0 for points, None for faces)
    - 内側vmap: 面に対して (None for point, axis=0 for faces)

    Args:
        face_v0, face_v1, face_v2: 全面の頂点 (F, 3)
        points: 射影対象点 (N, 3)

    Returns:
        distances: (N, F), projected: (N, F, 3)
    """
    # フラット化された二重vmap: (N, 3) x (F, 3) -> (N, F)
    all_dists, all_projs = jax.vmap(
        jax.vmap(_project_single_point_to_face, in_axes=(None, 0, 0, 0)),
        in_axes=(0, None, None, None)
    )(points, face_v0, face_v1, face_v2)
    return all_dists, all_projs


def _compute_barycentric_coords(
    p: jnp.ndarray,
    v0: jnp.ndarray,
    v1: jnp.ndarray,
    v2: jnp.ndarray
) -> jnp.ndarray:
    """重心座標を計算（バッチ版）

    Args:
        p: 点 (B, 3)
        v0, v1, v2: 三角形の頂点 (B, 3)

    Returns:
        bary: 重心座標 (B, 3)
    """
    e0 = v1 - v0
    e1 = v2 - v0
    e2 = p - v0
    d00 = jnp.sum(e0 * e0, axis=-1)
    d01 = jnp.sum(e0 * e1, axis=-1)
    d11 = jnp.sum(e1 * e1, axis=-1)
    d20 = jnp.sum(e2 * e0, axis=-1)
    d21 = jnp.sum(e2 * e1, axis=-1)
    # Cramer's ruleによる重心座標計算
    denom = d00 * d11 - d01 * d01 + BARYCENTRIC_DENOM_EPS
    lambda1 = (d11 * d20 - d01 * d21) / denom
    lambda2 = (d00 * d21 - d01 * d20) / denom
    lambda0 = 1.0 - lambda1 - lambda2
    return jnp.stack([lambda0, lambda1, lambda2], axis=-1)


def _project_to_face(
    geom_dict: Dict[str, jnp.ndarray],
    points: jnp.ndarray,
    face_idx: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """点を面に投影し、重心座標を計算

    Args:
        geom_dict: 幾何情報辞書
        points: 3D点 (B, 3)
        face_idx: 面インデックス (B,)

    Returns:
        bary_coords: 重心座標 (B, 3)
        projected_points: 投影後の点 (B, 3)
    """
    v0 = geom_dict["face_vertex_0"][face_idx]
    v1 = geom_dict["face_vertex_1"][face_idx]
    v2 = geom_dict["face_vertex_2"][face_idx]

    e1 = v1 - v0
    e2 = v2 - v0
    normal = jnp.cross(e1, e2)
    normal_norm = jnp.linalg.norm(normal, axis=-1, keepdims=True) + NORMAL_NORM_EPS
    normal = normal / normal_norm

    to_point = points - v0
    dist_to_plane = jnp.sum(to_point * normal, axis=-1, keepdims=True)
    projected = points - dist_to_plane * normal

    bary_coords = _compute_barycentric_coords(projected, v0, v1, v2)

    # 境界処理: 重心座標が[0,1]範囲外の場合の処理
    # jnp.whereを使用してJIT互換の条件分岐を実現
    # - λ0 < 0: 点が三角形外（v1-v2エッジにクランプ）
    # - λ1 < 0: 点が三角形外（v0-v2エッジにクランプ）
    # - λ2 < 0: 点が三角形外（v0-v1エッジにクランプ）
    projected_points = jnp.where(
        bary_coords[:, 0:1] < 0,
        _project_to_edge(projected, v1, v2),
        projected
    )
    projected_points = jnp.where(
        bary_coords[:, 1:2] < 0,
        _project_to_edge(projected_points, v0, v2),
        projected_points
    )
    projected_points = jnp.where(
        bary_coords[:, 2:3] < 0,
        _project_to_edge(projected_points, v0, v1),
        projected_points
    )

    bary_coords = _compute_barycentric_coords(projected_points, v0, v1, v2)
    bary_coords = jnp.clip(bary_coords, 0.0, 1.0)
    bary_sum = jnp.sum(bary_coords, axis=-1, keepdims=True) + BARYCENTRIC_DENOM_EPS
    bary_coords = bary_coords / bary_sum

    return bary_coords, projected_points


@jax.jit
def projx(
    geom_dict,
    points: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    """3D点をメッシュ表面に投影（全面探索・JIT化）

    Args:
        geom_dict: 幾何情報辞書（face_vertex_0/1/2を含む）
        points: 3D点 (B, 3)

    Returns:
        dict:
            - face_idx: 最近傍面インデックス (B,)
            - bary_coords: 重心座標 (B, 3)
            - projected_points: 射影点 (B, 3)
    """
    distances, projected = _compute_dist_to_all_faces_jit(
        geom_dict["face_vertex_0"],
        geom_dict["face_vertex_1"],
        geom_dict["face_vertex_2"],
        points
    )
    face_idx = jnp.argmin(distances, axis=1)
    projected_points = _select_by_index(projected, face_idx)
    bary_coords, _ = _project_to_face(geom_dict, points, face_idx)
    return {
        'face_idx': face_idx,
        'bary_coords': bary_coords,
        'projected_points': projected_points
    }


@jax.jit
def _compute_dist_to_candidate_faces_jit(
    face_v0: jnp.ndarray,
    face_v1: jnp.ndarray,
    face_v2: jnp.ndarray,
    points: jnp.ndarray,
    candidate_face_indices: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """候補面のみへの射影距離を計算（局所探索用・JIT化）

    face_idx_hintの隣接面（K面）のみ距離計算する。
    -1パディングの候補は距離を1e10に設定してargminで除外。

    Args:
        face_v0, face_v1, face_v2: 全面の頂点 (F, 3)
        points: 射影対象点 (N, 3)
        candidate_face_indices: 候補面インデックス (N, K), -1パディング

    Returns:
        face_idx: 最近傍面インデックス (N,)
        distances: 最小距離 (N,)
        projected: 射影点 (N, 3)
    """
    def _single_point_candidates(point, cand_indices):
        """1点に対してK個の候補面への距離を計算"""
        def _dist_to_candidate(f_idx):
            v0 = face_v0[f_idx]
            v1 = face_v1[f_idx]
            v2 = face_v2[f_idx]
            dist, proj = _project_single_point_to_face(point, v0, v1, v2)
            # -1パディングの候補は距離を1e10に設定
            dist = jnp.where(f_idx >= 0, dist, 1e10)
            return dist, proj

        # K個の候補面に対してvmap
        dists, projs = jax.vmap(_dist_to_candidate)(cand_indices)  # (K,), (K, 3)
        best = jnp.argmin(dists)
        return cand_indices[best], dists[best], projs[best]

    # N点に対してvmap
    face_idx, distances, projected = jax.vmap(
        _single_point_candidates
    )(points, candidate_face_indices)

    return face_idx, distances, projected


@jax.jit
def projx_local(
    geom_dict,
    points: jnp.ndarray,
    face_idx_hint: jnp.ndarray,
    face_neighbors: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    """3D点をメッシュ表面に投影（局所探索・JIT化）

    face_idx_hintの1-ring隣接面（K≈20面）のみ探索し、
    projxの全面探索（O(F)）に比べてメモリを大幅削減。

    Args:
        geom_dict: 幾何情報辞書（face_vertex_0/1/2を含む）
        points: 3D点 (N, 3)
        face_idx_hint: 前ステップの面インデックス (N,)
        face_neighbors: 面の1-ring隣接面テーブル (F, max_K), -1パディング

    Returns:
        dict:
            - face_idx: 最近傍面インデックス (N,)
            - bary_coords: 重心座標 (N, 3)
            - projected_points: 射影点 (N, 3)
    """
    # face_idx_hintの隣接面を取得: (N,) → (N, K)
    candidate_face_indices = face_neighbors[face_idx_hint]  # (N, K)

    face_idx, _, projected_points = _compute_dist_to_candidate_faces_jit(
        geom_dict["face_vertex_0"],
        geom_dict["face_vertex_1"],
        geom_dict["face_vertex_2"],
        points,
        candidate_face_indices,
    )

    bary_coords, _ = _project_to_face(geom_dict, points, face_idx)

    return {
        'face_idx': face_idx,
        'bary_coords': bary_coords,
        'projected_points': projected_points,
    }


def proju(geom_dict, x: jnp.ndarray, u: jnp.ndarray, face_idx=None) -> jnp.ndarray:
    """速度ベクトルを接空間に射影（FMOGG準拠・バッチ専用）

    法線方向成分を除去してメッシュの接平面に射影。
    face_idx提供時はprojx全面探索をスキップし、直接法線を計算。

    Args:
        geom_dict: 幾何情報辞書（JIT互換）
        x: 点 (B, 3) - バッチ専用
        u: 速度ベクトル (B, 3) - バッチ専用
        face_idx: 面インデックス (B,) - 提供時はprojxスキップ

    Returns:
        u_proj: 接空間に射影された速度 (B, 3)

    Raises:
        ValueError: 入力が2D配列でない場合（単点入力は非対応）
    """
    # 入力次元チェック（バッチ専用）
    if x.ndim != 2 or u.ndim != 2:
        raise ValueError(
            f"proju requires 2D batch inputs. Got x.ndim={x.ndim}, u.ndim={u.ndim}. "
            "For single point, use x[None, :] to add batch dimension."
        )
    # Python if分岐: face_idx有無で異なるJITトレースがキャッシュされる
    if face_idx is not None:
        return _proju_with_face_idx(geom_dict, x, u, face_idx)
    return _proju_impl(geom_dict, x, u)


def _compute_face_normals(geom_dict, face_idx: jnp.ndarray) -> jnp.ndarray:
    """face_idxから面法線を計算（共通カーネル）

    _proju_implと_proju_with_face_idxで共有。

    Args:
        geom_dict: 幾何情報辞書
        face_idx: 面インデックス (B,)

    Returns:
        normals: 正規化された面法線 (B, 3)
    """
    def compute_single_normal(f_idx):
        v0 = geom_dict["face_vertex_0"][f_idx]
        v1 = geom_dict["face_vertex_1"][f_idx]
        v2 = geom_dict["face_vertex_2"][f_idx]
        e1 = v1 - v0
        e2 = v2 - v0
        n = jnp.cross(e1, e2)
        n = n / (jnp.linalg.norm(n) + NORMAL_NORM_EPS)
        return n

    return jax.vmap(compute_single_normal)(face_idx)


@jax.jit
def _proju_impl(geom_dict, x: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
    """proju内部実装（projx全面探索あり・JIT化）"""
    result = projx(geom_dict, x)
    face_idx = result['face_idx']
    normals = _compute_face_normals(geom_dict, face_idx)
    dot_product = jnp.sum(normals * u, axis=-1, keepdims=True)
    u_proj = u - dot_product * normals
    return u_proj


@jax.jit
def _proju_with_face_idx(
    geom_dict, x: jnp.ndarray, u: jnp.ndarray, face_idx: jnp.ndarray
) -> jnp.ndarray:
    """proju内部実装（face_idx提供時、projxスキップ・JIT化）

    face_idxから法線を直接計算し、O(F)全面探索を回避。
    _proju_implと数学的に同値（同一face_idxの場合）。

    Args:
        geom_dict: 幾何情報辞書
        x: 点 (B, 3) - 未使用だがシグネチャ一貫性のため維持
        u: 速度ベクトル (B, 3)
        face_idx: 面インデックス (B,)

    Returns:
        u_proj: 接空間に射影された速度 (B, 3)
    """
    del x  # face_idx直接参照のため不要
    normals = _compute_face_normals(geom_dict, face_idx)
    dot_product = jnp.sum(normals * u, axis=-1, keepdims=True)
    u_proj = u - dot_product * normals
    return u_proj
