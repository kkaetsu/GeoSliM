"""固有関数補間モジュール

メッシュ上の任意の点における固有関数値を、最近傍頂点または重心座標補間で取得する。
sphere/torusではフーリエ基底・球面調和関数の解析的評価を行う。

JIT互換性:
    interpolate_eigenfunctions()はJIT内部から呼ばれる。
    manifold_type文字列やdim/n_eigenvectors等のPython intはJITトレーサーと非互換のため、
    JITコンテキストでは_jit_eigfn_evaluator（モジュール変数）を使用する。
    set_eigfn_evaluator()でJIT前に1回だけ設定する。
"""

from functools import partial
from typing import Callable, Optional

import jax
import jax.numpy as jnp

from core.projection import projx, _project_to_face


# ---------------------------------------------------------------------------
# JIT互換の固有関数評価器（モジュール変数）
# ---------------------------------------------------------------------------
# batch_matching.pyのcreate_batched_matching_fn()から1回だけ設定される。
# manifold_type/dim/n_eigenvectorsを事前にバインドした関数を保持する。
# JITトレース時にPython関数として呼ばれるため、文字列・int引数が具体値のまま使える。
_jit_eigfn_evaluator: Optional[Callable[[dict, jnp.ndarray], jnp.ndarray]] = None


def set_eigfn_evaluator(geom_dict: dict) -> None:
    """geom_dictのmanifold_typeに基づいてJIT互換の固有関数評価器を設定する。

    JIT内部でinterpolate_eigenfunctions()が呼ばれる前に、1回だけ呼ぶ。
    manifold_type/dim/n_eigenvectorsを具体値としてクロージャにバインドし、
    JITトレーサーとの非互換を回避する。

    Args:
        geom_dict: 幾何情報辞書（manifold_type文字列を含む元のdict）
    """
    global _jit_eigfn_evaluator

    manifold_type = geom_dict.get("manifold_type", "mesh")

    if manifold_type == "sphere":
        dim = int(geom_dict.get("dim", 3))
        n_eig = int(geom_dict["n_eigenvectors"])
        if dim > 3:
            from core.manifolds.sphere_harmonics_sd import compute_sphere_eigenfunctions_sd
            def _eval_sphere_sd(_geom_dict, points):
                return compute_sphere_eigenfunctions_sd(points, dim, n_eig)
            _jit_eigfn_evaluator = _eval_sphere_sd
        else:
            from core.manifolds.sphere_harmonics import compute_sphere_eigenfunctions
            def _eval_sphere(_geom_dict, points):
                return compute_sphere_eigenfunctions(points, n_eig)
            _jit_eigfn_evaluator = _eval_sphere

    elif manifold_type == "torus":
        from core.manifolds.torus_fourier import compute_torus_eigenfunctions
        dim = int(geom_dict["dim"])
        n_eig = int(geom_dict["n_eigenvectors"])
        def _eval_torus(_geom_dict, points):
            return compute_torus_eigenfunctions(points, dim, n_eig)
        _jit_eigfn_evaluator = _eval_torus

    elif manifold_type == "graph":
        # graph: Nystrom拡張で任意の連続点の固有関数値を評価
        # degrees: 正規化Laplacian固有ベクトルのNystrom拡張に必要
        from core.nystrom_extension import nystrom_eigenfunctions

        graph_nodes = geom_dict["vertices"]       # (N, d) JAX配列
        eigvecs = geom_dict["eigenvectors"]       # (N, K) JAX配列
        eigvals = geom_dict["eigenvalues"]        # (K,) JAX配列
        sigma = float(geom_dict.get("sigma", 1.0))
        degrees = geom_dict.get("degrees", None)  # (N,) or None

        def _eval_graph(_geom_dict, points):
            return nystrom_eigenfunctions(
                points, graph_nodes, eigvecs, eigvals, sigma, degrees
            )
        _jit_eigfn_evaluator = _eval_graph

    else:
        # mesh: evaluator不要（geom_dictから直接補間）
        _jit_eigfn_evaluator = None


def interpolate_eigenfunctions(geom_dict,
    points: jnp.ndarray,
    use_barycentric: bool = True,
) -> jnp.ndarray:
    """任意の点での固有関数値を補間

    manifold_typeに基づいてdispatch:
    - mesh (デフォルト): 重心座標補間 or 最近傍補間
    - sphere: 球面調和関数の解析的評価
    - torus: フーリエ基底の解析的評価

    JIT内部から呼ばれる場合:
        _jit_eigfn_evaluatorが設定されていればそれを使う（sphere/torus用）。
        set_eigfn_evaluator()でmanifold_type/dim/n_eigenvectorsが事前バインドされており、
        JITトレーサーとの型非互換を回避する。

    非JITコンテキスト（テスト等）:
        geom_dict["manifold_type"]文字列で直接dispatch。

    Args:
        geom_dict: 幾何情報辞書
        points: 点座標 (B, D)
        use_barycentric: メッシュの場合の補間方法（デフォルト: True）
            sphere/torusでは無視される（解析的評価のため補間不要）

    Returns:
        phi: 固有関数値 (B, k)
    """
    # JIT互換パス: sphere/torusでset_eigfn_evaluator()が呼ばれている場合
    if _jit_eigfn_evaluator is not None:
        return _jit_eigfn_evaluator(geom_dict, points)

    # 非JITパス / meshパス: geom_dictから直接dispatch
    manifold_type = geom_dict.get("manifold_type", "mesh")

    if manifold_type == "sphere":
        dim = geom_dict.get("dim", 3)
        n_eig = geom_dict["n_eigenvectors"]
        if dim > 3:
            from core.manifolds.sphere_harmonics_sd import compute_sphere_eigenfunctions_sd
            return compute_sphere_eigenfunctions_sd(points, dim, n_eig)
        else:
            from core.manifolds.sphere_harmonics import compute_sphere_eigenfunctions
            return compute_sphere_eigenfunctions(points, n_eig)
    elif manifold_type == "torus":
        from core.manifolds.torus_fourier import compute_torus_eigenfunctions
        return compute_torus_eigenfunctions(points, geom_dict["dim"], geom_dict["n_eigenvectors"])

    elif manifold_type == "graph":
        from core.nystrom_extension import nystrom_eigenfunctions
        return nystrom_eigenfunctions(
            points,
            geom_dict["vertices"],
            geom_dict["eigenvectors"],
            geom_dict["eigenvalues"],
            float(geom_dict.get("sigma", 1.0)),
            geom_dict.get("degrees", None),
        )

    # mesh: 既存コード（変更なし）
    # JIT化された内部関数に渡す前に非JAX型キーを除外
    mesh_geom = {k: v for k, v in geom_dict.items() if k != "manifold_type"}

    has_face_keys = (
        "face_vertex_0" in mesh_geom and
        "face_vertex_1" in mesh_geom and
        "face_vertex_2" in mesh_geom
    )

    if use_barycentric and has_face_keys:
        return _interpolate_barycentric(mesh_geom, points)
    else:
        return _interpolate_nearest(mesh_geom, points)


@jax.jit
def _interpolate_barycentric(geom_dict, points: jnp.ndarray) -> jnp.ndarray:
    """重心座標補間（JIT化）"""
    proj_result = projx(geom_dict, points)
    return interpolate_eigenfunctions_barycentric(geom_dict,
        proj_result['face_idx'],
        proj_result['bary_coords']
    )


@jax.jit
def _interpolate_nearest(geom_dict, points: jnp.ndarray) -> jnp.ndarray:
    """最近傍頂点補間（JIT化）"""
    dists = jnp.linalg.norm(
        points[:, None, :] - geom_dict["vertices"][None, :, :],
        axis=-1
    )
    nearest_idx = jnp.argmin(dists, axis=1)
    return geom_dict["eigenvectors"][nearest_idx]


@jax.jit
def interpolate_barycentric_with_face_idx(
    geom_dict,
    points: jnp.ndarray,
    face_idx: jnp.ndarray,
) -> jnp.ndarray:
    """face_idxから直接重心座標補間（projx呼び出しをスキップ）

    projx_localで既にface_idxが判明している場合に使用。
    projxのO(F)全面探索を回避し、指定面への射影+補間のみ実行。

    Args:
        geom_dict: 幾何情報辞書
        points: 3D点 (B, 3)
        face_idx: 面インデックス (B,)

    Returns:
        phi: 固有関数値 (B, K)
    """
    bary_coords, _ = _project_to_face(geom_dict, points, face_idx)
    return interpolate_eigenfunctions_barycentric(geom_dict, face_idx, bary_coords)


@jax.jit
def interpolate_eigenfunctions_barycentric(geom_dict,
    face_idx: jnp.ndarray,
    bary_coords: jnp.ndarray
) -> jnp.ndarray:
    """重心座標を使用して固有関数値を補間（JIT化）

    Args:
        geom_dict: 幾何情報辞書
            - geom_dictはPyTreeとして動的に渡す
        face_idx: 面インデックス (B,)
        bary_coords: 重心座標 (B, 3)

    Returns:
        phi: 固有関数値 (B, k)
    """
    v0_idx = geom_dict["faces"][face_idx, 0]
    v1_idx = geom_dict["faces"][face_idx, 1]
    v2_idx = geom_dict["faces"][face_idx, 2]

    phi_v0 = geom_dict["eigenvectors"][v0_idx]
    phi_v1 = geom_dict["eigenvectors"][v1_idx]
    phi_v2 = geom_dict["eigenvectors"][v2_idx]

    phi = (
        bary_coords[:, 0:1] * phi_v0 +
        bary_coords[:, 1:2] * phi_v1 +
        bary_coords[:, 2:3] * phi_v2
    )

    return phi
