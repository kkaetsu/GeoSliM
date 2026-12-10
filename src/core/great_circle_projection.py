"""Gram-Schmidt大円射影モジュール: S^{d-1} → S^1.

QR分解 (Mezzadri 2006) の代替として、2本のGaussianベクトルの
Gram-Schmidt直交化で V_{d,2} からHaar一様にサンプリングする。
k=2の場合、QRと数学的に等価だが実装がシンプルで、
d次元によってはGPU上で高速（d=4096: GS 19.5ms vs QR 27.0ms, CPU L=512）。

用途:
- ssw_slice.py: LB固有関数空間 S^{K-1} での大円スライス
- geodesic_slice_sd.py: ambient空間 S^{d-1} での大円スライス
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

_EPS = 1e-12


class GreatCircleProjection(NamedTuple):
    """大円射影の結果をまとめるコンテナ.

    Attributes:
        U: (d, 2) ランダム平面の直交基底
        Y: (N, 2) 平面への直交射影の2次元座標
        Z: (N, 2) 大円上の2次元座標（各行が単位長）
        theta: (N,) 角度 atan2 ∈ (-π, π]
        X_hat: (N, d) 元空間に戻した大円上の点
        valid: (N,) 射影ノルムが十分大きいか（bool）
    """
    U: jax.Array
    Y: jax.Array
    Z: jax.Array
    theta: jax.Array
    X_hat: jax.Array
    valid: jax.Array


def sample_random_plane(key: jax.Array, d: int, eps: float = _EPS) -> jax.Array:
    """ランダムな2次元部分空間の直交規格化基底 U ∈ R^{d×2} を返す.

    2本の独立 N(0,I_d) ベクトルをGram-Schmidt直交化。
    V_{d,2} 上のHaar測度に対応（QR分解 Mezzadri 2006 と数学的に等価）。

    Args:
        key: PRNGキー
        d: 次元数（d >= 2 必須）
        eps: 数値安全用閾値

    Returns:
        U: (d, 2) 正規直交2フレーム
    """
    k1, k2 = jax.random.split(key, 2)

    g1 = jax.random.normal(k1, (d,))
    u1 = g1 / jnp.linalg.norm(g1)

    g2 = jax.random.normal(k2, (d,))
    r = g2 - jnp.dot(u1, g2) * u1
    r_norm = jnp.linalg.norm(r)

    # g2がu1とほぼ平行になる確率は高次元では指数的に小さいが、
    # NaN回避のためフォールバックを用意
    def fallback_basis(_):
        idx = jnp.argmin(jnp.abs(u1))
        e = jax.nn.one_hot(idx, d, dtype=u1.dtype)
        rr = e - u1[idx] * u1
        return rr / jnp.linalg.norm(rr)

    def normal_basis(_):
        return r / jnp.maximum(r_norm, eps)

    u2 = jax.lax.cond(r_norm < eps, fallback_basis, normal_basis, operand=None)

    U = jnp.stack([u1, u2], axis=1)  # (d, 2)
    return U


@partial(jax.jit, static_argnames=("n_projections", "dim"))
def sample_plane_directions_gs(
    key: jax.Array,
    n_projections: int,
    dim: int,
    eps: float = _EPS,
) -> jnp.ndarray:
    """Gram-Schmidtで V_{dim,2} から L 個の正規直交2フレームをサンプリング.

    sample_stiefel_directions (QR版) のドロップイン代替。
    出力shape・意味論は同一: (L, dim, 2) の正規直交行列。

    Args:
        key: PRNGキー
        n_projections: 方向数L
        dim: 次元d（d >= 2 必須）
        eps: 数値安全用閾値

    Returns:
        U: (L, dim, 2) 各方向の正規直交2フレーム
    """
    keys = jax.random.split(key, n_projections)

    def _sample_one(k):
        return sample_random_plane(k, d=dim, eps=eps)

    return jax.vmap(_sample_one)(keys)


@jax.jit
def project_to_great_circle_from_plane(
    X: jax.Array,
    U: jax.Array,
    eps: float = _EPS,
) -> GreatCircleProjection:
    """S^{d-1}上の点群を2次元部分空間で定義される大円に射影.

    Args:
        X: (N, d) S^{d-1}上の点（各行がほぼ単位ベクトル）
        U: (d, 2) ランダム平面の直交基底

    Returns:
        GreatCircleProjection NamedTuple:
          Y     = X @ U                  : 平面への直交射影の2次元座標
          Z     = Y / ||Y||              : 大円上の2次元座標
          theta = atan2(Z[:,1], Z[:,0])  : 大円上の角度
          X_hat = Z @ U.T                : 元空間での大円上の点
          valid : 射影ノルムが十分大きいか
    """
    Y = X @ U  # (N, 2)
    norms = jnp.linalg.norm(Y, axis=1, keepdims=True)  # (N, 1)
    valid = (norms[:, 0] > eps)

    # 0割り回避。invalid行は [1, 0] に置換
    safe_norms = jnp.where(valid[:, None], norms, 1.0)
    Z = Y / safe_norms
    Z = jnp.where(valid[:, None], Z, jnp.array([1.0, 0.0], dtype=X.dtype))

    theta = jnp.arctan2(Z[:, 1], Z[:, 0])  # (N,)
    X_hat = Z @ U.T  # (N, d)

    return GreatCircleProjection(
        U=U, Y=Y, Z=Z, theta=theta, X_hat=X_hat, valid=valid,
    )


def project_to_random_great_circle(
    key: jax.Array,
    X: jax.Array,
    eps: float = _EPS,
) -> GreatCircleProjection:
    """ワンショット版: ランダム平面生成 + 大円射影.

    Args:
        key: PRNGキー
        X: (N, d) S^{d-1}上の点群
        eps: 数値安全用閾値

    Returns:
        GreatCircleProjection
    """
    d = X.shape[1]
    U = sample_random_plane(key, d=d, eps=eps)
    return project_to_great_circle_from_plane(X, U, eps=eps)
