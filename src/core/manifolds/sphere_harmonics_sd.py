"""S^{d-1} 上の実球面調和関数（超球面調和関数）

再帰的構成:
  S^1 (d=2) を基底ケースとし、S^{n-1} → S^n の再帰で構築する。
  点 x ∈ S^{d-1} をデカルト座標 (x_1, ..., x_d) で受け取り、
  x = (cos θ, sin θ · ω) の分解を再帰的に適用する。

  degree ℓ, internal degree m (0 ≤ m ≤ ℓ) の調和関数:
    Y_{ℓ,m,j}(θ, ω) = N_{ℓ,m,d} · (sin θ)^m · C_{ℓ-m}^{m+(d-2)/2}(cos θ) · Z_{m,j}(ω)
  ここで:
    C_n^α(x) = Gegenbauer多項式
    Z_{m,j}(ω) = S^{d-2} 上の degree m の調和関数（再帰）
    N_{ℓ,m,d} = 正規化定数

Gegenbauer多項式:
  漸化式で計算（scipy不使用、JAX純粋実装）。
  C_0^α(x) = 1
  C_1^α(x) = 2αx
  C_{n+1}^α(x) = (2(n+α)x · C_n^α(x) - (n+2α-1) · C_{n-1}^α(x)) / (n+1)

正規化:
  S^{d-1} 上で直交正規基底となるように正規化する。
  ∫_{S^{d-1}} Y_i Y_j dσ = δ_{ij} · |S^{d-1}| / K_total
  ただしモンテカルロ検証では一様サンプルの Gram 行列で検証するため、
  定数倍は許容される。
"""

from math import comb

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln as _gammaln


# =====================================================================
# Gegenbauer 多項式（JAX 純粋実装）
# =====================================================================


def gegenbauer(n: int, alpha: float, x: jnp.ndarray) -> jnp.ndarray:
    """Gegenbauer多項式 C_n^α(x) を漸化式で計算する。

    C_0^α(x) = 1
    C_1^α(x) = 2αx
    C_{k+1}^α(x) = (2(k+α)x · C_k^α(x) - (k+2α-1) · C_{k-1}^α(x)) / (k+1)

    Args:
        n: 多項式の次数（非負整数）
        alpha: パラメータ α > 0
        x: 評価点 (任意形状の配列)

    Returns:
        C_n^α(x) と同じ形状の配列
    """
    if n == 0:
        return jnp.ones_like(x)
    if n == 1:
        return 2 * alpha * x

    # lax.fori_loop で漸化式を計算
    def body_fn(k, carry):
        c_prev, c_curr = carry
        c_next = (2 * (k + alpha) * x * c_curr - (k + 2 * alpha - 1) * c_prev) / (k + 1)
        return (c_curr, c_next)

    c0 = jnp.ones_like(x)
    c1 = 2 * alpha * x
    _, result = jax.lax.fori_loop(1, n, body_fn, (c0, c1))
    return result


# =====================================================================
# 正規化定数（numpy/scipy で事前計算）
# =====================================================================


def _gegenbauer_norm_sq(n: int, alpha: float) -> float:
    """Gegenbauer多項式の重み付きL2ノルム二乗を計算する。

    ∫_{-1}^{1} [C_n^α(x)]^2 (1 - x^2)^{α - 1/2} dx
    = π · 2^{1-2α} · Γ(n + 2α) / [n! · (n + α) · Γ(α)^2]

    α = 0 の場合は Chebyshev 多項式に退化し、n=0: π, n≥1: π/2 を返す。

    Args:
        n: 多項式の次数
        alpha: パラメータ α ≥ 0

    Returns:
        ノルム二乗 h_n^α
    """
    if alpha == 0.0:
        # Chebyshev limit: C_n^0 → T_n(x) · 2/n for n≥1, C_0^0 = 1
        # ∫ T_n^2 / √(1-x^2) dx = π (n=0), π/2 (n≥1)
        # But Gegenbauer C_n^0(x) = (2/n) T_n(x) for n≥1, C_0^0 = 1
        # So ∫ [C_n^0]^2 (1-x^2)^{-1/2} dx = (4/n^2)(π/2) = 2π/n^2 for n≥1
        # For n=0: π
        if n == 0:
            return np.pi
        return 2 * np.pi / n**2

    # General formula using log-gamma for numerical stability
    log_h = (
        np.log(np.pi)
        + (1 - 2 * alpha) * np.log(2)
        + _gammaln(n + 2 * alpha)
        - _gammaln(n + 1)
        - np.log(n + alpha)
        - 2 * _gammaln(alpha)
    )
    return float(np.exp(log_h))


# =====================================================================
# 再帰的球面調和関数構成
# =====================================================================


def _multiplicity_sd(d: int, ell: int) -> int:
    """S^{d-1} 上の degree ℓ の球面調和関数の重複度。

    d=1 の場合: S^0 = {+1, -1}
      ℓ=0: 1 (定数関数), ℓ=1: 1 (x → x), ℓ≥2: 0

    d=2 の場合: S^1 (円周)
      ℓ=0: 1, ℓ≥1: 2 (cos ℓφ, sin ℓφ)

    d≥3 の場合:
      N(d, ℓ) = C(ℓ+d-1, d-1) - C(ℓ+d-3, d-1)
    """
    if d == 1:
        if ell <= 1:
            return 1
        return 0
    if d == 2:
        return 1 if ell == 0 else 2
    return comb(ell + d - 1, d - 1) - comb(ell + d - 3, d - 1)


def _max_ell_for_k(d: int, n_eigenfunctions: int) -> int:
    """K個の固有関数に必要な最大degree ℓ を求める。"""
    total = 0
    ell = 0
    while total < n_eigenfunctions:
        total += _multiplicity_sd(d, ell)
        if total >= n_eigenfunctions:
            return ell
        ell += 1
    return ell


# =====================================================================
# S^1 基底ケース
# =====================================================================


def _harmonics_s1(phi: jnp.ndarray, max_ell: int) -> jnp.ndarray:
    """S^1 上の実フーリエ基底を計算する。

    ℓ=0: 1/√(2π)
    ℓ≥1: cos(ℓφ)/√π, sin(ℓφ)/√π

    Args:
        phi: 角度 (N,) in [0, 2π)
        max_ell: 最大 degree

    Returns:
        (N, K) ここで K = 1 + 2*max_ell
    """
    cols = [jnp.ones_like(phi) / jnp.sqrt(2 * jnp.pi)]
    for ell in range(1, max_ell + 1):
        cols.append(jnp.cos(ell * phi) / jnp.sqrt(jnp.pi))
        cols.append(jnp.sin(ell * phi) / jnp.sqrt(jnp.pi))
    return jnp.stack(cols, axis=-1)


# =====================================================================
# 再帰的固有関数評価
# =====================================================================


def _eval_harmonics_recursive(points: jnp.ndarray, d: int, max_ell: int) -> jnp.ndarray:
    """S^{d-1} 上の点で球面調和関数を再帰的に評価する。

    x ∈ R^d, |x|=1 → x = (cos θ, sin θ · ω) where ω ∈ S^{d-2}

    Base case: d=2 (S^1) → フーリエ基底
    Recursion: d→d, using S^{d-2} harmonics

    Args:
        points: (N, d) S^{d-1} 上の点
        d: 埋め込み次元
        max_ell: 最大 degree

    Returns:
        (N, K) ただし K = Σ_{ℓ=0}^{max_ell} N(d, ℓ)
    """
    N = points.shape[0]

    # Base case: S^1 (d=2)
    if d == 2:
        # points: (N, 2) → 角度 φ = atan2(x_2, x_1)
        phi = jnp.arctan2(points[:, 1], points[:, 0])
        return _harmonics_s1(phi, max_ell)

    # Recursive case: x = (cos θ, sin θ · ω)
    cos_theta = points[:, 0]  # (N,)
    rest = points[:, 1:]      # (N, d-1)

    # sin θ = |rest| （数値安全性のため clamp）
    sin_theta = jnp.linalg.norm(rest, axis=-1)  # (N,)
    sin_theta_safe = jnp.maximum(sin_theta, 1e-12)

    # ω = rest / sin θ ∈ S^{d-2}
    omega = rest / sin_theta_safe[:, None]  # (N, d-1)

    # S^{d-2} 上の全調和関数を再帰的に計算
    sub_harmonics = _eval_harmonics_recursive(omega, d - 1, max_ell)
    # sub_harmonics: (N, K_sub) ただし K_sub = Σ_{m=0}^{max_ell} N(d-1, m)

    # S^{d-2} の調和関数を degree ごとにインデックスで分離
    sub_offsets = []
    offset = 0
    for m in range(max_ell + 1):
        mult = _multiplicity_sd(d - 1, m)
        sub_offsets.append((offset, mult))
        offset += mult

    # S^{d-1} の調和関数を構築
    columns = []
    for ell in range(max_ell + 1):
        for m in range(ell + 1):
            sub_start, sub_mult = sub_offsets[m]
            if sub_mult == 0:
                continue

            # Gegenbauer パラメータ
            alpha = m + (d - 2) / 2.0
            k = ell - m  # Gegenbauer degree

            # C_k^α(cos θ)
            c_val = gegenbauer(k, alpha, cos_theta)  # (N,)

            # (sin θ)^m
            sin_m = jnp.power(sin_theta_safe, m)  # (N,)
            # m=0 のとき sin_theta_safe^0 = 1 だが、θ≈0,π でも問題ない

            # 正規化定数
            h = _gegenbauer_norm_sq(k, alpha)
            norm = 1.0 / np.sqrt(h) if h > 0 else 1.0

            # radial 部分: norm * sin^m * C_k^α(cos θ)
            radial = norm * sin_m * c_val  # (N,)

            # angular 部分: S^{d-2} の degree m 調和関数
            sub_block = sub_harmonics[:, sub_start:sub_start + sub_mult]  # (N, sub_mult)

            # 結合: radial[:, None] * sub_block → (N, sub_mult)
            block = radial[:, None] * sub_block
            columns.append(block)

    return jnp.concatenate(columns, axis=-1)


# =====================================================================
# 公開 API
# =====================================================================


def compute_sphere_eigenfunctions_sd(
    points: jnp.ndarray, d: int, n_eigenfunctions: int
) -> jnp.ndarray:
    """S^{d-1} 上の点での球面調和関数値を計算する。

    入力のdtypeのまま計算する。Gegenbauer漸化式は低次(ℓ≤20程度)では
    float32で十分な精度が得られる。

    Args:
        points: (N, d) S^{d-1} 上の点（デカルト座標、|x|=1）
        d: 埋め込み次元（S^{d-1} ⊂ R^d）
        n_eigenfunctions: 固有関数数 K

    Returns:
        phi: (N, K) 各固有関数の値（入力と同じdtype）
    """
    max_ell = _max_ell_for_k(d, n_eigenfunctions)
    harmonics = _eval_harmonics_recursive(points, d, max_ell)
    return harmonics[:, :n_eigenfunctions]
